"""Test fused online conductance learning on a Slurm GPU."""

import copy
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

try:
    import pytest
except ModuleNotFoundError as exc:
    if exc.name != "pytest":
        raise

    def _no_op_decorator(*args, **kwargs):
        return lambda function: function

    def _skip(reason):
        print(f"SKIP {reason}")
        raise SystemExit(0)

    pytest = SimpleNamespace(
        fixture=_no_op_decorator,
        mark=SimpleNamespace(parametrize=_no_op_decorator),
        skip=_skip,
    )

if __name__ == "__main__":
    # Direct script execution starts with tests/models on the import path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from btorch.models import KernelOptions, environ
from btorch.models.connection import PairSTDP, SparseConnection, SymmetricSTDP, Synapse
from btorch.models.connection.plasticity import ExternalSignal, PlasticityEvents, PlasticityRule
from btorch.models.functional import init_net_state
from btorch.models.kernels.fused_plasticity_plugin import FusedPlasticityPlugin, TraceSpec
from btorch.models.neurons import Izhikevich
from btorch.models.rnn import (
    ConductanceRecurrentNN,
    FusedConductanceRecurrentNN,
    PlasticFusedConductanceRecurrentNN,
)
from btorch.models.synapse import HeterConductancePSC

DT = 0.2
HOLD = 5
PULSE = 60_000.0
PUSH = KernelOptions(connection="triton", connection_method="push")


@pytest.fixture(autouse=True)
def gpu_context():
    # Test the allocation first so collection and skips never query login CUDA.
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        pytest.skip("requires a Slurm allocation with CUDA")
    with torch.no_grad(), environ.context(dt=DT):
        yield


def _make_network(n=256, rule_kind="symmetric", non_identity_perm=False, seed=0):
    """Clone a small deterministic recurrent network into both runners."""
    ids = torch.arange(n)
    half = n // 2
    pre = torch.cat((ids, ids[:half]))
    post = torch.cat(
        (
            (ids[:half] + 1) % half,
            (ids[half:] - half + 1) % (n - half) + half,
            (ids[:half] + 2) % half,
        )
    )
    receptor = (pre >= half).long() + (pre >= half + (n - half) // 2).long()
    plastic = pre < half
    rng = torch.Generator(device="cpu").manual_seed(seed)
    weight = 0.125 + torch.rand(pre.numel(), generator=rng, dtype=torch.float32) / 16
    lo = torch.where(plastic, 0.0625, weight)
    hi = torch.where(plastic, 0.5, weight)
    if rule_kind is None:
        rule = None
    elif rule_kind == "btsp":
        rule = MockBTSPRule(lo, hi)
    else:
        pair = rule_kind == "pair"
        if pair:
            # Put separate plastic edges close to each bound.
            near_lo = torch.arange(pre.numel()) < half
            weight = torch.where(
                plastic, torch.where(near_lo, lo + 1 / 64, hi - 1 / 64), weight
            )
        rule_type = PairSTDP if pair else SymmetricSTDP
        rule = rule_type(
            a_plus=plastic.float() * (0.25 if pair else 0.03),
            a_minus=plastic.float() * (0.25 if pair else 0.0),
            w_min=lo,
            w_max=hi,
            trace_scope="neuron",
        )

    # At most two sources per destination/receptor slot keeps the push sum
    # independent of atomic arrival order while exercising E, PV and SST.
    connection = SparseConnection.from_edges(
        pre,
        post,
        n,
        n,
        Synapse(weight=weight, receptor=receptor, n_receptor=3, plasticity=rule),
        method="auto",
    )
    neuron = Izhikevich(
        n,
        c_m=100.0,
        k=0.7,
        v_rest=-60.0,
        v_threshold=-40.0,
        v_peak=25.0,
        v_reset=-55.0,
        a=0.03,
        b=-2.0,
        d=30.0,
        hard_reset=True,
    )
    synapse = HeterConductancePSC(
        n,
        3,
        None,
        connection,
        tau_syn=[5.0, 7.0, 11.0],
        reversal_potential=[0.0, -70.0, -75.0],
    )
    reference = ConductanceRecurrentNN(
        neuron, synapse, backend=PUSH, update_state_names=(), cudagraph=False
    ).to(device="cuda", dtype=torch.float32)
    init_net_state(reference, batch_size=1, device="cuda", dtype=torch.float32)
    neuron.v.copy_(neuron.v_rest)
    neuron.u.zero_()
    # Capture warmup must restore the starting conductance and trace values.
    synapse.base_psc.psc.fill_(0.03125)
    if rule_kind == "pair":
        rule.pre_trace.fill_(1)
        rule.post_trace.fill_(1)
    if non_identity_perm:
        cache = connection.cache
        assert cache.identity_perm
        # Swap the two columns within each E receptor row. The row pointers
        # stay valid, and the outgoing permutation must use the new CSR slots.
        perm = cache.perm.clone()
        perm[: 2 * half] ^= 1
        cache.col.copy_(cache.col[perm])
        cache.t_perm.copy_(perm[cache.t_perm])
        cache.perm.copy_(perm)
        cache.identity_perm = False

    fused_type = (
        FusedConductanceRecurrentNN if rule is None else PlasticFusedConductanceRecurrentNN
    )
    return reference, fused_type.from_reference(copy.deepcopy(reference), cudagraph=True)


def _pulse_frames(net, frames, *, period=2):
    drive = net.neuron.v.new_zeros((frames, *net.neuron.v.shape))
    drive[::period] = PULSE
    return drive


def _step_reference(reference, inputs, hold=HOLD):
    return torch.stack(
        [
            reference.single_step_forward(frame)[0]
            for frame in inputs.repeat_interleave(hold, dim=0)
        ]
    )


def _assert_physical(fused, reference, result, spikes):
    assert torch.equal(result["spikes"], spikes)
    for actual, expected in (
        (fused.neuron.v, reference.neuron.v),
        (fused.neuron.u, reference.neuron.u),
        (fused.synapse.base_psc.psc, reference.synapse.base_psc.psc),
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-4)


def _assert_stdp(fused, reference, initial):
    actual, expected = fused.synapse.linear, reference.synapse.linear
    mask = expected.plasticity.w_min < expected.plasticity.w_max
    for name in ("pre_trace", "post_trace"):
        torch.testing.assert_close(
            getattr(actual.plasticity, name),
            getattr(expected.plasticity, name),
            rtol=0,
            atol=1e-4,
        )
    torch.testing.assert_close(
        actual.weight.value[mask], expected.weight.value[mask], rtol=0, atol=1e-5
    )
    assert torch.equal(expected.weight.value[~mask], initial[~mask])
    assert torch.equal(actual.weight.value[~mask], initial[~mask])


def test_static_fused_zero_regression():
    reference, fused = _make_network(rule_kind=None)
    initial = reference.synapse.linear.weight.value.clone()
    inputs = _pulse_frames(reference, 4)
    result = fused.run_chunk(inputs, hold_steps=HOLD)
    assert result["metadata"]["cudagraph"] is True
    spikes = _step_reference(reference, inputs)
    assert spikes.any() and (spikes == 0).any()
    _assert_physical(fused, reference, result, spikes)
    assert torch.equal(fused.synapse.linear.weight.value, initial)
    assert torch.equal(reference.synapse.linear.weight.value, initial)


@pytest.mark.parametrize("cudagraph", [False, True])
def test_symmetric_stdp_alignment(cudagraph):
    reference, fused = _make_network()
    conn = reference.synapse.linear
    mask = conn.plasticity.a_plus > 0
    initial = conn.weight.value.clone()
    inputs = _pulse_frames(reference, 20, period=10)
    result = fused.run_chunk(inputs, hold_steps=HOLD, cudagraph=cudagraph)
    assert result["metadata"]["cudagraph"] is cudagraph
    assert result["metadata"]["steps"] == 100
    spikes = _step_reference(reference, inputs)
    assert (spikes[0, 0, conn.pre[mask]] * spikes[0, 0, conn.post[mask]]).all()
    assert torch.equal(conn.weight.value[mask], conn.plasticity.w_max[mask])
    assert torch.equal(
        fused.synapse.linear.weight.value[mask], conn.plasticity.w_max[mask]
    )
    _assert_physical(fused, reference, result, spikes)
    _assert_stdp(fused, reference, initial)


def test_pair_stdp_coincident_single_clip():
    reference, fused = _make_network(rule_kind="pair")
    conn = reference.synapse.linear
    rule = conn.plasticity
    mask = rule.a_plus > 0
    initial = conn.weight.value.clone()
    amount = rule.a_plus[mask] * torch.exp(-DT / rule.tau_plus)
    before = initial[mask]
    lo, hi = rule.w_min[mask], rule.w_max[mask]
    # The equal strict-past traces make the two increments cancel. Clipping
    # either increment in isolation would move edges away from a bound.
    depression_first = ((before - amount).clamp(lo, hi) + amount).clamp(lo, hi)
    potentiation_first = ((before + amount).clamp(lo, hi) - amount).clamp(lo, hi)
    assert (depression_first > before).any()
    assert (potentiation_first < before).any()

    inputs = _pulse_frames(reference, 1)
    result = fused.run_chunk(inputs)
    assert result["metadata"]["cudagraph"] is True
    spikes = _step_reference(reference, inputs, hold=1)
    assert spikes.all()
    _assert_physical(fused, reference, result, spikes)
    _assert_stdp(fused, reference, initial)
    assert torch.equal(conn.weight.value, initial)
    assert torch.equal(fused.synapse.linear.weight.value, initial)


def test_non_identity_perm_plastic():
    reference, fused = _make_network(non_identity_perm=True)
    ref_conn, conn = reference.synapse.linear, fused.synapse.linear
    assert not conn.cache.identity_perm
    initial = ref_conn.weight.value.clone()
    # A single coincident step increases heterogeneous weights and leaves
    # headroom so the learned values retain their individual edge identities.
    inputs = _pulse_frames(reference, 1)
    result = fused.run_chunk(inputs)
    assert result["metadata"]["cudagraph"] is True
    spikes = _step_reference(reference, inputs, hold=1)
    _assert_physical(fused, reference, result, spikes)
    _assert_stdp(fused, reference, initial)
    mask = ref_conn.plasticity.a_plus > 0
    assert (ref_conn.weight.value[mask] > initial[mask]).all()
    # The prepared chunk retains the transient connection._run_weight after
    # the connection's sparse run scope closes.
    runtime = next(iter(fused._fused_chunks.values()))
    expected_run_weight = ref_conn.weight.value[ref_conn.cache.perm]
    assert runtime.run_weight is not conn.weight.value
    torch.testing.assert_close(runtime.run_weight, expected_run_weight, rtol=0, atol=1e-5)
    assert torch.equal(runtime.run_weight, conn.weight.value[conn.cache.perm])


def test_external_inplace_normalization_no_rebuild():
    reference, fused = _make_network(non_identity_perm=True)
    conn = fused.synapse.linear
    initial = conn.weight.value.clone()
    # Equal shapes allow replay. One spike per chunk leaves room below w_max
    # so both the propagated conductance and the weights retain the scaling.
    inputs = _pulse_frames(reference, 1)
    r1 = fused.run_chunk(inputs)
    _assert_physical(fused, reference, r1, _step_reference(reference, inputs, hold=1))
    _assert_stdp(fused, reference, initial)
    assert r1["metadata"]["prepared_calls"] == 1
    for net in (reference, fused):
        connection = net.synapse.linear
        plastic_mask = connection.plasticity.a_plus > 0
        connection.weight.value[plastic_mask] *= 0.75
    r2 = fused.run_chunk(inputs)
    assert r2["metadata"]["prepared_calls"] == 2
    assert r2["metadata"]["cudagraph"] is True
    _assert_physical(fused, reference, r2, _step_reference(reference, inputs, hold=1))
    _assert_stdp(fused, reference, initial)


class MockBTSPRule(PlasticityRule):
    """Advance eligibility and instructive traces and propose a BTSP update."""

    state_domains = {"et": "segment", "is_trace": "post"}

    def __init__(self, lo, hi):
        super().__init__(lo, hi, signals={"plateau": ExternalSignal("post", time_first=True)})
        self.register_memory("et", 0.0, sizes=())
        self.register_memory("is_trace", 0.0, sizes=())

    def single_step_forward(self, weight, events, dt):
        # The reference loop applies the proposal on the plugin's update bins.
        et = self.et.reshape(-1)
        is_trace = self.is_trace.reshape(-1)
        et.mul_(0.8).add_(events.segment_arrival)
        is_trace.mul_(0.7).add_(events.signals["plateau"], alpha=0.35)
        overlap = et[events.segment_index] * is_trace[events.post_index]
        gain = torch.sigmoid(4.0 * (overlap - 0.4))
        loss = torch.sigmoid(2.0 * (overlap - 0.1))
        return 0.04 * gain * (self.w_max - weight) - 0.02 * loss * (weight - self.w_min)

    def fused_plasticity_plugin(self, connection, dt):
        return MockBTSPPlugin(self, connection)


def _btsp_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def update(
        edge_ids, pre, post, et, instructive, weight, lo, hi,
        count: tl.constexpr, block: tl.constexpr,
    ):
        slot = tl.program_id(0) * block + tl.arange(0, block)
        valid = slot < count
        edge = tl.load(edge_ids + slot, valid, 0)
        source = tl.load(pre + edge, valid, 0)
        target = tl.load(post + edge, valid, 0)
        eligibility = tl.load(et + source, valid, 0.0)
        instruction = tl.load(instructive + target, valid, 0.0)
        overlap = eligibility * instruction
        gain = 1.0 / (1.0 + tl.exp(-4.0 * (overlap - 0.4)))
        loss = 1.0 / (1.0 + tl.exp(-2.0 * (overlap - 0.1)))
        w = tl.load(weight + edge, valid, 0.0)
        low = tl.load(lo + edge, valid, 0.0)
        high = tl.load(hi + edge, valid, 0.0)
        delta = 0.04 * gain * (high - w) - 0.02 * loss * (w - low)
        tl.store(weight + edge, tl.maximum(low, tl.minimum(high, w + delta)), valid)

    return update


class MockBTSPPlugin(FusedPlasticityPlugin):
    """Use the fused traces and launch one fixed-grid kernel on update bins."""

    post_update_stride = 5

    def __init__(self, rule, connection):
        self.rule = rule
        self.pre = connection.pre.to(torch.int32)
        self.post = connection.post.to(torch.int32)

    def state_tensors(self):
        return [self.rule.et, self.rule.is_trace]

    def signal_specs(self):
        return self.rule.signals

    def plastic_edge_mask(self, connection):
        return self.rule.w_min < self.rule.w_max

    def trace_spec(self, connection, dt):
        # Every neuron owns one zero-delay source segment in this fixture.
        pre_to_segment = torch.arange(
            connection.n_pre, device=self.pre.device, dtype=torch.int32
        )
        self.update = _btsp_kernel()
        return TraceSpec(
            self.rule.et.flatten(),
            self.rule.is_trace.flatten(),
            pre_to_segment,
            decay_pre=0.8,
            decay_post=0.7,
            gain_post=0.35,
            post_signal="plateau",
        )

    def pre_push_spec(self, connection):
        return None

    def launch_post_update(self, step, runtime, signals):
        count = runtime.topology.n_edges
        self.update[((count + 127) // 128,)](
            runtime.topology.edge_ids,
            self.pre,
            self.post,
            self.rule.et,
            self.rule.is_trace,
            runtime.canonical_weight,
            self.rule.w_min,
            self.rule.w_max,
            count,
            128,
            enable_fp_fusion=False,
        )


def test_mock_btsp_plugin_cudagraph():
    reference, fused = _make_network(rule_kind="btsp")
    conn = reference.synapse.linear
    rule = conn.plasticity
    # Run physical dynamics through the Torch backend and explicitly schedule
    # the independent Torch BTSP proposals after each step's propagation.
    conn.plasticity = None
    reference = ConductanceRecurrentNN(
        reference.neuron,
        reference.synapse,
        backend=KernelOptions(connection="torch", connection_method="pull"),
        update_state_names=(),
        cudagraph=False,
    )
    inputs = _pulse_frames(reference, 6, period=3)
    plateau = inputs.new_zeros((len(inputs), inputs.shape[-1]))
    plateau[0, ::2] = 0.5
    plateau[1, 1::2] = 1.0
    plateau[4] = 0.75
    initial = conn.weight.value.clone()
    result = fused.run_chunk(inputs, hold_steps=HOLD, plasticity_signals={"plateau": plateau})
    assert result["metadata"]["cudagraph"] is True

    spikes = []
    for step, frame in enumerate(inputs.repeat_interleave(HOLD, dim=0)):
        z = reference.single_step_forward(frame)[0]
        spikes.append(z)
        activity = z.flatten()
        events = PlasticityEvents(
            activity[conn.pre],
            activity[conn.post],
            {"plateau": plateau[step // HOLD]},
            segment_index=conn.pre,
            post_index=conn.post,
            segment_arrival=activity,
        )
        delta = rule.single_step_forward(conn.weight.value, events, DT)
        if step % MockBTSPPlugin.post_update_stride == 0:
            conn.weight.value.copy_((conn.weight.value + delta).clamp(rule.w_min, rule.w_max))

    _assert_physical(fused, reference, result, torch.stack(spikes))
    actual = fused.synapse.linear
    mask = rule.w_min < rule.w_max
    assert (conn.weight.value[mask] != initial[mask]).any()
    torch.testing.assert_close(actual.weight.value, conn.weight.value, rtol=0, atol=1e-5)
    for name in ("et", "is_trace"):
        torch.testing.assert_close(
            getattr(actual.plasticity, name), getattr(rule, name), rtol=0, atol=1e-5
        )
    assert torch.equal(actual.weight.value[~mask], initial[~mask])


if __name__ == "__main__":
    import traceback

    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        print("SKIP requires a Slurm allocation with CUDA")
        raise SystemExit(0)

    cases = (
        (test_static_fused_zero_regression, ()),
        (test_symmetric_stdp_alignment, (False,)),
        (test_symmetric_stdp_alignment, (True,)),
        (test_pair_stdp_coincident_single_clip, ()),
        (test_non_identity_perm_plastic, ()),
        (test_external_inplace_normalization_no_rebuild, ()),
        (test_mock_btsp_plugin_cudagraph, ()),
    )
    failed = False
    with torch.no_grad(), environ.context(dt=DT):
        for test, args in cases:
            name = test.__name__
            if args:
                name += f"[cudagraph={args[0]}]"
            try:
                test(*args)
            except Exception:
                failed = True
                print(f"{name} FAIL")
                traceback.print_exc()
            else:
                print(f"{name} PASS")
    raise SystemExit(int(failed))
