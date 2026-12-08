"""Define plasticity plugins for the fused conductance runtime."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class TraceSpec:
    pre_trace: Tensor | None
    post_trace: Tensor | None
    pre_to_segment: Tensor | None
    decay_pre: float
    decay_post: float
    gain_pre: float = 1.0
    gain_post: float = 1.0
    pre_signal: str | None = None
    post_signal: str | None = None


@dataclass
class PrePushSpec:
    symmetric: bool
    a_plus: Tensor
    a_minus: Tensor
    w_min: Tensor
    w_max: Tensor


@dataclass
class PlasticTopology:
    edge_ids: Tensor
    post_ids: Tensor
    post_crow: Tensor
    post_pre: Tensor
    post_edge_id: Tensor
    post_run_id: Tensor
    csr_to_canon: Tensor
    update_run: bool

    @property
    def n_post_p(self) -> int:
        return int(self.post_ids.numel())

    @property
    def n_edges(self) -> int:
        return int(self.edge_ids.numel())


def build_plastic_topology(connection, mask: Tensor, update_run: bool) -> PlasticTopology:
    """Group plastic edges by postsynaptic neuron for the update kernel"""
    device = connection.indices.device
    mask = mask.to(device=device, dtype=torch.bool).reshape(-1)
    edge_ids = torch.nonzero(mask, as_tuple=False).flatten().to(torch.int32)
    empty = torch.empty(0, dtype=torch.int32, device=device)
    csr_to_canon = (
        connection.cache.perm.to(device=device, dtype=torch.int32).contiguous()
        if update_run
        else empty
    )
    if edge_ids.numel() == 0:
        post_crow = torch.zeros(1, dtype=torch.int32, device=device)
        return PlasticTopology(
            edge_ids, empty, post_crow, empty, empty, empty, csr_to_canon, update_run
        )

    pre = connection.pre.index_select(0, edge_ids.long()).long()
    post = connection.post.index_select(0, edge_ids.long()).long()
    order = torch.argsort(post * int(connection.n_pre) + pre, stable=True)
    post_s = post.index_select(0, order)
    pre_s = pre.index_select(0, order).to(torch.int32).contiguous()
    eid_s = edge_ids.index_select(0, order).contiguous()
    post_ids, counts = torch.unique_consecutive(post_s, return_counts=True)
    post_ids = post_ids.to(torch.int32).contiguous()
    post_crow = torch.zeros(post_ids.numel() + 1, dtype=torch.int32, device=device)
    post_crow[1:] = torch.cumsum(counts.to(torch.int32), dim=0)

    post_run_id = empty
    if update_run:
        inv = torch.empty(connection.nnz, dtype=torch.int32, device=device)
        inv[connection.cache.perm] = torch.arange(
            connection.nnz, dtype=torch.int32, device=device
        )
        post_run_id = inv.index_select(0, eid_s.long()).contiguous()
    return PlasticTopology(
        edge_ids, post_ids, post_crow, pre_s, eid_s, post_run_id, csr_to_canon, update_run
    )


class FusedPlasticityPlugin:
    """Provide plasticity state and hooks to the fused runtime"""

    post_update_stride: int = 1

    def state_tensors(self) -> list[Tensor]:
        return []

    def signal_specs(self) -> dict:
        return {}

    def plastic_edge_mask(self, connection) -> Tensor:
        raise NotImplementedError

    def trace_spec(self, connection, dt: float) -> TraceSpec | None:
        return None

    def pre_push_spec(self, connection) -> PrePushSpec | None:
        return None

    def launch_post_update(self, step: int, runtime, signals: dict) -> None:
        pass

    def signature_extra(self) -> tuple:
        return ()


def _plugin_factory(plasticity):
    if plasticity is None:
        return None
    fn = getattr(plasticity, "fused_plasticity_plugin", None)
    if callable(fn):
        return fn
    raise NotImplementedError(f"Fused plasticity does not support {type(plasticity).__name__}")


class _PairSTDPPlugin(FusedPlasticityPlugin):
    def __init__(self, rule, *, symmetric: bool = False):
        if getattr(rule, "trace_scope", None) != "neuron":
            raise NotImplementedError("Fused STDP requires trace_scope='neuron'")
        self.rule = rule
        self.symmetric = bool(symmetric)

    def state_tensors(self) -> list[Tensor]:
        return [self.rule.pre_trace, self.rule.post_trace]

    def signal_specs(self) -> dict:
        return {}

    def plastic_edge_mask(self, connection) -> Tensor:
        ap = self.rule.a_plus
        am = self.rule.a_minus
        mask = (ap > 0) if self.symmetric else ((ap > 0) | (am > 0))
        return mask.expand(connection.nnz).to(
            device=connection.indices.device, dtype=torch.bool
        )

    def trace_spec(self, connection, dt: float) -> TraceSpec:
        device = connection.indices.device
        connection.cache.prepare_delay_segments(connection.n_pre, 1)
        seg_pre = connection.cache.segment_pre
        pre_to_seg = torch.full((connection.n_pre,), -1, dtype=torch.int32, device=device)
        pre_to_seg[seg_pre] = torch.arange(seg_pre.numel(), dtype=torch.int32, device=device)
        dt_t = torch.tensor(float(dt), dtype=torch.float32, device=device)
        decay_pre = float(torch.exp(-dt_t / self.rule.tau_plus).item())
        decay_post = float(torch.exp(-dt_t / self.rule.tau_minus).item())
        return TraceSpec(
            pre_trace=self.rule.pre_trace.reshape(-1),
            post_trace=self.rule.post_trace.reshape(-1),
            pre_to_segment=pre_to_seg,
            decay_pre=decay_pre,
            decay_post=decay_post,
        )

    def pre_push_spec(self, connection) -> PrePushSpec:
        return PrePushSpec(
            symmetric=self.symmetric,
            a_plus=self.rule.a_plus.contiguous(),
            a_minus=self.rule.a_minus.contiguous(),
            w_min=self.rule.w_min.contiguous(),
            w_max=self.rule.w_max.contiguous(),
        )

    def launch_post_update(self, step: int, runtime, signals: dict) -> None:
        topo = runtime.topology
        if topo.n_post_p == 0:
            return

        import triton

        from .fused_plasticity_kernels import _plastic_kernels

        post_stdp_update = _plastic_kernels()[2]
        spec = runtime.pre_push_spec
        post_stdp_update[(triton.cdiv(topo.n_post_p, 128),)](
            topo.post_ids,
            topo.post_crow,
            topo.post_pre,
            topo.post_edge_id,
            topo.post_run_id if topo.update_run else runtime.dummy_i32,
            runtime.canonical_weight,
            runtime.run_weight,
            runtime.output["spikes"][step, 0],
            runtime.pre_trace_minus,
            spec.a_plus,
            spec.w_min,
            spec.w_max,
            0 if spec.a_plus.ndim == 0 else 1,
            0 if spec.w_min.ndim == 0 else 1,
            0 if spec.w_max.ndim == 0 else 1,
            topo.n_post_p,
            POST_TILE=128,
            BLOCK=256,
            UPDATE_RUN=topo.update_run,
            enable_fp_fusion=False,
        )

    def signature_extra(self) -> tuple:
        from .fused_conductance import _tensor_signature

        return (
            type(self.rule),
            self.symmetric,
            _tensor_signature(self.rule.a_plus),
            _tensor_signature(self.rule.a_minus),
            _tensor_signature(self.rule.tau_plus),
            _tensor_signature(self.rule.tau_minus),
            _tensor_signature(self.rule.w_min),
            _tensor_signature(self.rule.w_max),
        )
