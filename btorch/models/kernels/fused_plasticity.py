"""Run FP32 fused conductance chunks with online plasticity."""

import math
import time

import torch
from torch import Tensor

from .. import environ
from ..ode import _exp_euler_coefficient
from .adapters import connection_scope
from .fused_conductance import _indices, _kernels, _tensor_signature
from .fused_plasticity_kernels import _plastic_kernels
from .fused_plasticity_plugin import (
    FusedPlasticityPlugin,
    PlasticTopology,
    PrePushSpec,
    TraceSpec,
    _PairSTDPPlugin,
    _plugin_factory,
    build_plastic_topology,
)
from .options import KernelOptions

__all__ = [
    "FusedPlasticityPlugin", "PlasticTopology", "PrePushSpec", "TraceSpec",
    "_PairSTDPPlugin", "_plugin_factory", "build_plastic_topology", "run_chunk",
]

_NEURON_PARAMETERS = ("c_m", "k", "v_rest", "v_threshold", "v_peak", "a", "b", "d", "v_reset")


def _physical_states(module):
    return [module.neuron.v, module.neuron.u, module.synapse.base_psc.psc, module.synapse.psc]


def _plastic_signature(module, plugin):
    synapse = module.synapse
    connection = synapse.linear
    parameters = [getattr(module.neuron, name) for name in _NEURON_PARAMETERS]
    parameters += [synapse.base_psc.tau_syn, synapse.base_psc.E]
    states = [connection.weight.value, *_physical_states(module), *plugin.state_tensors()]
    return (
        float(environ.get("dt")),
        connection.topology_version,
        connection.routing_version,
        tuple(_tensor_signature(t) for t in parameters),
        tuple((id(t), t.data_ptr(), tuple(t.shape), t.dtype, t.device) for t in states),
        plugin.signature_extra(),
    )


def _normalize_signal(val, n, n_frames, steps, device):
    if not isinstance(val, Tensor) or val.dtype != torch.float32 or not val.is_cuda or val.device != device:
        raise ValueError("Plasticity signals must be FP32 CUDA tensors on the input device")
    shape = val.shape
    if val.ndim == 0 or shape == (1,):
        return val.reshape(()), 0
    if shape in ((n,), (1, n)):
        return val.reshape(n).contiguous(), 0
    if shape in ((n_frames, n), (n_frames, 1, n)):
        return val.reshape(n_frames, n).contiguous(), 1
    if shape in ((steps, n), (steps, 1, n)):
        return val.reshape(steps, n).contiguous(), 2
    if shape == (n_frames,):
        return val.contiguous(), 1
    if shape == (steps,):
        return val.contiguous(), 2
    raise ValueError(f"Invalid plasticity signal shape {tuple(shape)}")


class _PlasticChunk:
    def __init__(self, module, inputs, hold, probes, groups, ng, stride, graph, plasticity_signals):
        import triton

        from ...sparse.runtime.kernels_triton_spikelist import SPIKE_BLOCK
        from ...sparse.runtime.ops import prepare_bound_forward
        from ...sparse.runtime.source_layout import BLOCK_WARPS, EDGE_BLOCK

        started = time.perf_counter()
        self.module, self.hold, self.stride = module, hold, stride
        self.n, self.r = n, r = module.neuron.v.numel(), module.synapse.n_receptor
        self.steps, self.p, self.ng = steps, p, ng = len(inputs) * hold, len(probes), ng
        device = inputs.device
        self.static_input = inputs.reshape(len(inputs), 1, n).clone()
        self.probes, self.groups = probes, groups
        self.probe_slot = torch.full((n,), -1, dtype=torch.int32, device=device)
        self.probe_slot[probes.long()] = torch.arange(p, dtype=torch.int32, device=device)

        def empty(*shape, dtype=torch.float32):
            return torch.empty(shape, dtype=dtype, device=device)

        self.output = dict(
            spikes=empty(steps, 1, n), packed_spikes=empty(steps, (n + 7) // 8, dtype=torch.uint8),
            pre_v_mv=empty(steps, p), post_v_mv=empty(steps, p), post_u=empty(steps, p),
            pre_g_ns=empty(steps, p, r), post_g_ns=empty(steps, p, r),
            pre_current_pa=empty(steps, p, r), external_pa=empty(steps, p),
            group_spikes=empty(steps, ng, dtype=torch.int32),
            group_current_sum_pa=empty(steps, ng, r), cell_current_sum_pa=empty(n, r, dtype=torch.float64),
            epsc_pa=empty(steps // stride if stride else 0, n),
            ipsc_pa=empty(steps // stride if stride else 0, n),
            errors=torch.zeros((), dtype=torch.int32, device=device),
        )
        self.old_v, self.charged_v, self.charged_u = empty(n), empty(n), empty(n)
        self.pre_trace_minus = torch.zeros(n, dtype=torch.float32, device=device)
        self.post_trace_minus = torch.zeros(n, dtype=torch.float32, device=device)
        self.dummy_f32 = torch.zeros(1, dtype=torch.float32, device=device)
        self.dummy_i32 = torch.zeros(1, dtype=torch.int32, device=device)
        self.parameters = [
            getattr(module.neuron, name).reshape(-1).expand(n).contiguous()
            for name in _NEURON_PARAMETERS
        ]
        base = module.synapse.base_psc
        self.tau = base.tau_syn.reshape(-1).expand(n * r).contiguous()
        self.reversal = base.E.reshape(-1).expand(n * r).contiguous()
        self.dt = float(environ.get("dt"))
        if not math.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("Positive finite dt required")
        self.phi = _exp_euler_coefficient(-1.0 / self.tau, self.dt)[0]
        self.block, self.grid = SPIKE_BLOCK, (triton.cdiv(n, SPIKE_BLOCK),)
        self.n_programs, self.edge_block, self.block_warps = 4, EDGE_BLOCK, BLOCK_WARPS
        connection = module.synapse.linear
        with connection_scope(KernelOptions(connection="triton", connection_method="push")):
            connection._begin_sparse_run(1, torch.float32, stable_addresses=True)
            try:
                cache = connection.cache
                self.canonical_weight = connection.weight.value
                self.run_weight = connection._run_weight
                self.update_run = self.run_weight is not self.canonical_weight
                self.prepared = prepare_bound_forward(
                    connection._route_token,
                    (cache.crow, cache.col, self.run_weight, self.output["spikes"][0],
                     cache.t_crow, cache.t_col, cache.t_perm, connection._max_density,
                     connection._run_task_values),
                )
                if self.prepared is None or self.prepared.spikes is None or self.prepared.prepare_sequence is None:
                    raise RuntimeError("Triton source-CSR push with a prepared spike list is required")
                self.route = connection.explain()
                self.t_crow = cache.t_crow.to(torch.int32).contiguous()
                self.t_col = cache.t_col.to(torch.int32).contiguous()
                self.t_perm = cache.t_perm.to(torch.int32).contiguous()
            finally:
                connection._end_sparse_run()

        self.plugin = _plugin_factory(connection.plasticity)(connection, self.dt)
        self.topology = build_plastic_topology(connection, self.plugin.plastic_edge_mask(connection), self.update_run)
        self.trace_spec = self.plugin.trace_spec(connection, self.dt)
        self.pre_push_spec = self.plugin.pre_push_spec(connection)
        self.static_signals: dict[str, tuple[Tensor, int]] = {
            name: (value.clone(), mode) for name, (value, mode) in plasticity_signals.items()
        }
        self.graph = None
        self._warmup(graph, device)
        self._last_weight_version = self.canonical_weight._version
        self.setup_s = time.perf_counter() - started
        self.signature = _plastic_signature(module, self.plugin)
        self.calls = 0

    def _warmup(self, graph, device):
        states = [*_physical_states(self.module), self.canonical_weight, *self.plugin.state_tensors()]
        if self.update_run:
            states.append(self.run_weight)
        snapshots = [value.clone() for value in states]

        def restore():
            for value, snapshot in zip(states, snapshots, strict=True):
                value.copy_(snapshot)

        current = torch.cuda.current_stream(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(current)
        try:
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self.body()
                    restore()
            current.wait_stream(stream)
            if graph:
                self.graph = torch.cuda.CUDAGraph()
                with torch.inference_mode(), torch.cuda.graph(self.graph, stream=stream):
                    self.body()
                current.wait_stream(stream)
                restore()
            torch.cuda.synchronize(device)
        except BaseException:
            current.wait_stream(stream)
            restore()
            raise

    def _trace_signal(self, name):
        if name is None:
            return self.dummy_f32, 0
        value, mode = self.static_signals[name]
        # The trace kernel indexes one value per neuron in every signal mode.
        if value.ndim == 0 or (value.ndim == 1 and mode):
            value = value[..., None].expand(*value.shape, self.n).contiguous()
        return value, mode

    def body(self):
        cell_plastic, push_packed_plastic, _ = _plastic_kernels()
        _, finish = _kernels()
        m, o = self.module, self.output
        queue = self.prepared.spikes
        spec = self.pre_push_spec
        if spec is None:
            consume = self.prepared.prepare_sequence(o["spikes"])
        for name in ("errors", "group_spikes", "group_current_sum_pa", "cell_current_sum_pa"):
            o[name].zero_()

        trace = self.trace_spec or TraceSpec(None, None, None, 1.0, 1.0)
        pre_sig, pre_sig_mode = self._trace_signal(trace.pre_signal)
        post_sig, post_sig_mode = self._trace_signal(trace.post_signal)
        for step in range(self.steps):
            cell_plastic[self.grid](
                m.neuron.v, m.neuron.u, m.synapse.base_psc.psc, m.synapse.psc,
                self.static_input, self.tau, self.phi, self.reversal, *self.parameters,
                self.old_v, self.charged_v, self.charged_u, o["spikes"], o["packed_spikes"],
                self.probe_slot, self.groups, o["pre_v_mv"], o["post_v_mv"], o["post_u"],
                o["pre_g_ns"], o["pre_current_pa"], o["external_pa"], o["epsc_pa"], o["ipsc_pa"],
                o["group_spikes"], o["group_current_sum_pa"], o["cell_current_sum_pa"], o["errors"],
                queue.degree, queue.indices, queue.cumulative, queue.counts, queue.output,
                self.n, self.r, self.p, self.ng, self.stride, self.hold, step, self.dt, self.block,
                trace.pre_trace if trace.pre_trace is not None else self.dummy_f32,
                trace.post_trace if trace.post_trace is not None else self.dummy_f32,
                trace.pre_to_segment if trace.pre_to_segment is not None else self.dummy_i32,
                self.pre_trace_minus, self.post_trace_minus, pre_sig, post_sig,
                trace.decay_pre, trace.decay_post, trace.gain_pre, trace.gain_post,
                trace.pre_trace is not None, trace.post_trace is not None,
                trace.pre_signal is not None, trace.post_signal is not None,
                pre_sig_mode, post_sig_mode, enable_fp_fusion=False,
            )
            if spec is None:
                consume(step)
            else:
                spikes = o["spikes"][step, 0]
                push_packed_plastic[(self.n_programs * queue.counts.numel(),)](
                    self.t_crow, self.t_col, self.t_perm, self.run_weight, self.canonical_weight,
                    self.topology.csr_to_canon if self.update_run else self.dummy_i32,
                    spikes, queue.indices, queue.cumulative, queue.counts, queue.output, spikes,
                    self.pre_trace_minus, self.post_trace_minus,
                    spec.a_plus, spec.a_minus, spec.w_min, spec.w_max,
                    self.n, self.n * self.r, self.block.bit_length(), self.n_programs,
                    0 if spec.a_plus.ndim == 0 else 1, 0 if spec.a_minus.ndim == 0 else 1,
                    0 if spec.w_min.ndim == 0 else 1, 0 if spec.w_max.ndim == 0 else 1,
                    BLOCK=self.edge_block, PERMUTE=True, SPIKE_BLOCK=self.block, N_RECEPTOR=self.r,
                    SYMMETRIC=spec.symmetric, UPDATE_CANON=self.update_run,
                    num_warps=self.block_warps, enable_fp_fusion=False,
                )
            if step % self.plugin.post_update_stride == 0:
                self.plugin.launch_post_update(step, self, self.static_signals)
            finish[self.grid](
                m.synapse.base_psc.psc, queue.output, self.reversal, self.old_v, m.synapse.psc,
                self.probe_slot, o["post_g_ns"], o["errors"], self.n, self.r, self.p, step,
                self.block, enable_fp_fusion=False,
            )

    def __call__(self, inputs, check, plasticity_signals):
        with torch.inference_mode():
            self.static_input.copy_(inputs.reshape_as(self.static_input))
            for name, (value, _) in plasticity_signals.items():
                self.static_signals[name][0].copy_(value)
            if self.update_run and self.canonical_weight._version != self._last_weight_version:
                perm = self.module.synapse.linear.cache.perm
                self.run_weight.copy_(self.canonical_weight.index_select(-1, perm))
            if self.graph is None:
                self.body()
            else:
                self.graph.replay()
        self._last_weight_version = self.canonical_weight._version
        self.calls += 1
        if self.module.neuron.pre_spike_v:
            self.module.neuron.v_pre_spike = self.charged_v.reshape(1, self.n)
            self.module.neuron.u_pre_spike = self.charged_u.reshape(1, self.n)
        if check and int(self.output["errors"]):
            raise FloatingPointError("Invalid V/U/conductance observed within fused chunk")
        return dict(self.output, metadata=dict(
            cudagraph=self.graph is not None, steps=self.steps, hold_steps=self.hold,
            setup_s=self.setup_s, prepared_calls=self.calls, route=self.route,
        ))


def run_chunk(
    module, inputs, *, hold_steps, probe_ids, group_index, current_stride,
    cudagraph, check, plasticity_signals=None,
):
    if torch.is_grad_enabled():
        raise RuntimeError("Fused plasticity execution is inference-only. Disable gradients.")
    if not isinstance(inputs, Tensor) or not inputs.is_cuda or inputs.dtype != torch.float32 or not inputs.is_contiguous():
        raise ValueError("Expected contiguous FP32 CUDA input")
    n = module.neuron.v.numel()
    if (
        module.neuron.v.shape != (1, n)
        or inputs.ndim not in (2, 3)
        or inputs.shape[1:] not in ((n,), (1, n))
    ):
        raise ValueError("Expected one network batch and input [frames,1,N] or [frames,N]")
    n_frames = len(inputs)
    if type(hold_steps) is not int or hold_steps < 1 or n_frames == 0:
        raise ValueError("Positive integer hold_steps and at least one input frame required")
    steps = n_frames * hold_steps
    if type(current_stride) is not int or current_stride < 0 or (current_stride and steps % current_stride):
        raise ValueError("current_stride must be zero or a positive divisor of chunk steps")
    device = inputs.device
    if any(t.dtype != torch.float32 or t.device != device for t in _physical_states(module)):
        raise ValueError("Fused physical states must be FP32 on the input device")

    connection = module.synapse.linear
    factory = _plugin_factory(connection.plasticity)
    if factory is None:
        raise ValueError("Fused plasticity requires a plasticity rule")
    plugin = factory(connection, float(environ.get("dt")))
    signals = {} if plasticity_signals is None else plasticity_signals
    if signals.keys() != plugin.signal_specs().keys():
        raise ValueError("Plasticity signal keys must match the plugin signal specs")
    signals = {name: _normalize_signal(value, n, n_frames, steps, device) for name, value in signals.items()}
    sig_modes = tuple(sorted((name, mode, tuple(value.shape)) for name, (value, mode) in signals.items()))
    key = (
        n_frames, hold_steps, current_stride, bool(cudagraph),
        _tensor_signature(probe_ids) if isinstance(probe_ids, Tensor) else repr(probe_ids),
        _tensor_signature(group_index) if isinstance(group_index, Tensor) else repr(group_index),
        ("plastic", sig_modes),
    )
    chunks = module._fused_chunks
    runtime = chunks.get(key)
    if runtime is None or runtime.signature != _plastic_signature(module, plugin):
        probes = _indices(probe_ids, n=n, device=device)
        groups = _indices(group_index, n=n, device=device, groups=True)
        ng = int(groups.max()) + 1 if group_index is not None else 0
        if ng > 32:
            raise ValueError("At most 32 recording groups are supported")
        runtime = _PlasticChunk(module, inputs, hold_steps, probes, groups, ng, current_stride, bool(cudagraph), signals)
        if key not in chunks and len(chunks) >= 4:
            chunks.pop(next(iter(chunks)))
        chunks[key] = runtime
    return runtime(inputs, check, signals)
