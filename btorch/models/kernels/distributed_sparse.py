"""Static-buffer GLIF3/AlphaPSC execution over the original destination CSR shards.

Connectivity stays sparse and destination-sharded. A fixed bit-packed spike raster is
exchanged instead of variable-length index packets, so no host scalar reads or
count collective are needed. Only firing source rows traverse their CSR edges.
"""
from types import SimpleNamespace

import torch
import torch.distributed as dist
import triton as tr
import triton.language as tl
from .backends.distributed_math import alpha_step, glif3_step


@tr.jit
def neuron_kernel(V, ASC, REF, PSC, H, DRIVE, CURRENT, REST, RESET, THRESH, TAU, CM,
                  K, AMP, TREF, PHIV, PHIA, PHIS, SPIKES, PACKED, COUNTS, BINS, CLOCK,
                  N: tl.constexpr, STATS: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    ok = i < N
    v = tl.load(V + i, ok, 0)
    a0 = tl.load(ASC + i * 2, ok, 0)
    a1 = tl.load(ASC + i * 2 + 1, ok, 0)
    r = tl.load(REF + i, ok, 0)
    p = tl.load(PSC + i, ok, 0)
    h = tl.load(H + i, ok, 0) + tl.load(DRIVE + i, ok, 0)
    rest = tl.load(REST + i, ok, 0)
    reset = tl.load(RESET + i, ok, 0)
    threshold = tl.load(THRESH + i, ok, 1)
    tau = tl.load(TAU + i, ok, 1)
    cm = tl.load(CM + i, ok, 1)
    x = p + tl.load(CURRENT + i, ok, 0)
    v, a0, a1, r, z = glif3_step(
        v, a0, a1, r, x, rest, reset, threshold, tau, cm,
        tl.load(K + i * 2, ok, 0), tl.load(K + i * 2 + 1, ok, 0),
        tl.load(AMP + i * 2, ok, 0), tl.load(AMP + i * 2 + 1, ok, 0),
        tl.load(TREF + i, ok, 0), tl.load(PHIV + i, ok, 0),
        tl.load(PHIA + i * 2, ok, 0), tl.load(PHIA + i * 2 + 1, ok, 0), ok,
    )
    p, h = alpha_step(p, h, tl.load(PHIS))
    tl.store(V + i, v, ok)
    tl.store(ASC + i * 2, a0, ok)
    tl.store(ASC + i * 2 + 1, a1, ok)
    tl.store(REF + i, r, ok)
    tl.store(PSC + i, p, ok)
    tl.store(H + i, h, ok)
    tl.store(DRIVE + i, 0., ok)
    tl.store(SPIKES + i, z.to(tl.uint8), ok)
    bits = z.to(tl.uint32) << (tl.arange(0, B) % 32)
    words = tl.sum(tl.reshape(bits, (B // 32, 32)), 1)
    word_idx = tl.program_id(0) * (B // 32) + tl.arange(0, B // 32)
    tl.store(PACKED + word_idx, words, word_idx < tl.cdiv(N, 32))
    if STATS:
        tl.store(COUNTS + i, tl.load(COUNTS + i, ok, 0) + z.to(tl.int64), ok)
        step = tl.load(CLOCK)
        tl.atomic_add(BINS + step // 100, tl.sum(z.to(tl.int32), 0).to(tl.int64), sem="relaxed")


@tr.jit
def sparse_push(ROW, COL, WEIGHT, SOURCE_IDS, PACKED, H, N: tl.constexpr,
                N_LOCAL: tl.constexpr,
                SOURCES: tl.constexpr, EDGES: tl.constexpr):
    i = tl.program_id(0) * SOURCES + tl.arange(0, SOURCES)
    src = tl.load(SOURCE_IDS + i, i < N, 0)
    owner = src // N_LOCAL
    local = src % N_LOCAL
    word = owner * tl.cdiv(N_LOCAL, 32) + local // 32
    flags = tl.load(PACKED + word, i < N, 0).to(tl.uint32)
    active = (((flags >> (local % 32)) & 1) != 0) & (i < N)
    if tl.sum(active.to(tl.int32), 0) > 0:
        start = tl.load(ROW + src, i < N, 0)
        end = tl.load(ROW + src + 1, i < N, 0)
        length = tl.where(active, end - start, 0)
        max_length = tl.max(length, 0)
        for offset in range(tl.cdiv(max_length, EDGES)):
            e = offset * EDGES + tl.arange(0, EDGES)
            mask = active[:, None] & (e[None, :] < length[:, None])
            edge = start[:, None] + e[None, :]
            col = tl.load(COL + edge, mask, 0)
            weight = tl.load(WEIGHT + edge, mask, 0)
            tl.atomic_add(H + col, weight, mask, sem="relaxed")


@tr.jit
def advance_clock(CLOCK):
    tl.store(CLOCK, tl.load(CLOCK) + 1)


class DistributedSparseGLIF3:
    """Advance a prepared float32 GLIF3/AlphaPSC shard with fixed-size spike exchange.

    Each rank supplies equally sized contiguous neuron shards and a source-row CSR
    block with global rows and local destination indices. The caller initializes an
    NCCL process group for multi-rank execution and determines the CUDA device.
    """

    def __init__(self, block, params, current, steps, world):
        if current.ndim != 1 or current.dtype != torch.float32 or not current.is_cuda:
            raise ValueError("current must be a one-dimensional CUDA float32 tensor")
        if steps <= 0 or current.numel() == 0 or world <= 0:
            raise ValueError("steps, shard size, and world must be positive")
        if world > 1 and (not dist.is_initialized() or dist.get_world_size() != world):
            raise ValueError("the initialized process group must match world")
        neuron = SimpleNamespace(**params)
        self.neuron, self.block = neuron, block
        self.n_local = current.numel()
        self.n = block.num_src
        if self.n != self.n_local * world or block.num_dst != self.n_local:
            raise ValueError("CSR dimensions must match the equally sized shards")
        self.world = world
        self.current = current.contiguous()
        self.v = neuron.v_rest.unsqueeze(0).clone()
        self.asc = torch.zeros((*current.shape, 2), device=current.device)
        self.ref = torch.zeros_like(current)
        self.psc = torch.zeros_like(current)
        self.h = torch.zeros_like(current)
        self.drive = torch.zeros_like(self.h)
        self.phiv = torch.expm1(0.1 * (-1. / neuron.tau)) / (-1. / neuron.tau)
        self.phia = torch.expm1(0.1 * (-neuron.k)) / (-neuron.k)
        tau_syn = torch.tensor(5., device=current.device)
        self.phis = torch.expm1(0.1 * (-1. / tau_syn)) / (-1. / tau_syn)
        self.local_spikes = torch.zeros(self.n_local, device=current.device, dtype=torch.uint8)
        # Nonempty source rows depend only on topology, never on current activity.
        self.source_ids = torch.nonzero(block.row_ptr[1:] > block.row_ptr[:-1]).flatten()
        self.packed_local = torch.zeros(tr.cdiv(self.n_local, 32), device=current.device, dtype=torch.int32)
        self.packed_global = torch.zeros(self.packed_local.numel() * world,
                                         device=current.device, dtype=torch.int32)
        self.counts = torch.zeros(self.n_local, device=current.device, dtype=torch.int64)
        self.bins = torch.zeros((steps + 99) // 100 + 1, device=current.device, dtype=torch.int64)
        self.clock = torch.zeros((), device=current.device, dtype=torch.int64)

    def reset(self):
        self.v.copy_(self.neuron.v_rest.unsqueeze(0))
        for x in (self.asc, self.ref, self.psc, self.h, self.drive, self.local_spikes,
                  self.counts, self.bins, self.clock):
            x.zero_()
        self.packed_local.zero_()
        self.packed_global.zero_()

    def clear_statistics(self):
        self.counts.zero_()
        self.bins.zero_()
        self.clock.zero_()

    def step(self, statistics=True):
        n = self.neuron
        neuron_kernel[(tr.cdiv(self.n_local, 256),)](
            self.v, self.asc, self.ref, self.psc, self.h, self.drive, self.current,
            n.v_rest, n.v_reset, n.v_threshold, n.tau, n.c_m, n.k, n.asc_amps,
            n.tau_ref, self.phiv, self.phia, self.phis, self.local_spikes,
            self.packed_local, self.counts, self.bins, self.clock, self.n_local, statistics, 256,
            enable_fp_fusion=False)
        if self.world > 1:
            dist.all_gather_into_tensor(self.packed_global, self.packed_local)
        else:
            self.packed_global.copy_(self.packed_local)
        if self.source_ids.numel():
            sparse_push[(tr.cdiv(self.source_ids.numel(), 16),)](self.block.row_ptr, self.block.col_idx,
                self.block.weight, self.source_ids, self.packed_global, self.drive,
                self.source_ids.numel(), self.n_local, 16, 32,
                enable_fp_fusion=False)
        if statistics:
            advance_clock[(1,)](self.clock)

    def capture(self, steps=100, statistics=True):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(steps):
                self.step(statistics)
        return graph
