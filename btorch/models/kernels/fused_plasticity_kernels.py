"""Fused Triton kernels for conductance dynamics and STDP."""

from functools import cache


@cache
def _plastic_kernels():
    """Return the lazily initialized Triton plasticity kernels."""
    import triton
    import triton.language as tl

    from ...sparse.runtime.kernels_triton_spikelist import _emit_spike_list

    @triton.jit
    def cell_plastic(
        V,
        U,
        G,
        PSC,
        X,
        TAU,
        PHI,
        REV,
        C,
        K,
        VR,
        VT,
        VP,
        A,
        B,
        D,
        VM,
        OLDV,
        CHARGEDV,
        CHARGEDU,
        Z,
        PACKED,
        PSLOT,
        GROUP,
        PV,
        QV,
        QU,
        PG,
        PI,
        PX,
        FE,
        FI,
        GC,
        GI,
        CELL_CURRENT_SUM,
        ERROR,
        DEGREE,
        ACTIVE,
        CUMULATIVE,
        COUNTS,
        ACCUMULATION,
        N: tl.constexpr,
        R: tl.constexpr,
        P: tl.constexpr,
        NG: tl.constexpr,
        STRIDE: tl.constexpr,
        HOLD: tl.constexpr,
        T,
        DT: tl.constexpr,
        BLOCK: tl.constexpr,
        PRE_TRACE,
        POST_TRACE,
        PRE_TO_SEG,
        PRE_MINUS,
        POST_MINUS,
        PRE_SIG,
        POST_SIG,
        DECAY_PRE,
        DECAY_POST,
        GAIN_PRE,
        GAIN_POST,
        HAS_PRE_TRACE: tl.constexpr,
        HAS_POST_TRACE: tl.constexpr,
        PRE_FROM_SIG: tl.constexpr,
        POST_FROM_SIG: tl.constexpr,
        PRE_SIG_MODE: tl.constexpr,
        POST_SIG_MODE: tl.constexpr,
    ):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < N
        v = tl.load(V + i, valid, 0)
        u = tl.load(U + i, valid, 0)
        x = tl.load(X + (T // HOLD) * N + i, valid, 0)
        slot = tl.load(PSLOT + i, valid, -1)
        total = tl.full((BLOCK,), 0.0, tl.float32)
        exc = total
        inh = total
        for r in tl.static_range(R):
            g = tl.load(G + i * R + r, valid, 0)
            rev = tl.load(REV + i * R + r, valid, 0)
            cur = g * (rev - v)
            previous_sum = tl.load(CELL_CURRENT_SUM + i * R + r, valid, 0.0)
            tl.store(
                CELL_CURRENT_SUM + i * R + r,
                previous_sum + cur.to(tl.float64),
                valid,
            )
            total = total + cur
            if r == 0:
                exc = cur
            else:
                inh = inh + cur
            if P > 0:
                tl.store(PG + (T * P + slot) * R + r, g, valid & (slot >= 0))
                tl.store(PI + (T * P + slot) * R + r, cur, valid & (slot >= 0))
            if NG > 0:
                group = tl.load(GROUP + i, valid, 0)
                for j in tl.static_range(NG):
                    value = tl.sum(tl.where(valid & (group == j), cur, 0.0))
                    tl.atomic_add(GI + (T * NG + j) * R + r, value, sem="relaxed")
            tau = tl.load(TAU + i * R + r, valid, 1.0)
            phi = tl.load(PHI + i * R + r, valid, 0.0)
            derivative = tl.div_rn(-g, tau)
            decayed = g + phi * derivative
            tl.store(G + i * R + r, decayed, valid)
            tl.store(ACCUMULATION + i * R + r, 0.0, valid)
        if STRIDE > 0:
            if T % STRIDE == 0:
                tl.store(FE + (T // STRIDE) * N + i, exc, valid)
                tl.store(FI + (T // STRIDE) * N + i, inh, valid)
        c = tl.load(C + i, valid, 1.0)
        k = tl.load(K + i, valid, 0.0)
        vr = tl.load(VR + i, valid, 0.0)
        vt = tl.load(VT + i, valid, 1.0)
        vp = tl.load(VP + i, valid, 1.0)
        a = tl.load(A + i, valid, 0.0)
        b = tl.load(B + i, valid, 0.0)
        d = tl.load(D + i, valid, 0.0)
        vm = tl.load(VM + i, valid, 0.0)
        quadratic = (k * (v - vr)) * (v - vt)
        drive = x + total
        vc = v + DT * tl.div_rn((drive + quadratic) - u, c)
        uc = u + DT * (a * (b * (vc - vr) - u))
        z = (tl.div_rn(vc - vp, vt - vm) >= 0.0).to(tl.float32)
        vn = vc - (vc - vm) * z
        un = uc + d * z
        tl.store(OLDV + i, v, valid)
        tl.store(CHARGEDV + i, vc, valid)
        tl.store(CHARGEDU + i, uc, valid)
        tl.store(V + i, vn, valid)
        tl.store(U + i, un, valid)
        tl.store(Z + T * N + i, z, valid)
        if P > 0:
            tl.store(PV + T * P + slot, v, valid & (slot >= 0))
            tl.store(QV + T * P + slot, vn, valid & (slot >= 0))
            tl.store(QU + T * P + slot, un, valid & (slot >= 0))
            tl.store(PX + T * P + slot, x, valid & (slot >= 0))
        bits = (z.to(tl.int32) << (i % 8)).reshape((BLOCK // 8, 8))
        packed = tl.sum(bits, 1)
        byte = tl.program_id(0) * (BLOCK // 8) + tl.arange(0, BLOCK // 8)
        tl.store(PACKED + T * tl.cdiv(N, 8) + byte, packed, byte < tl.cdiv(N, 8))
        _emit_spike_list(z, i, valid, DEGREE, ACTIVE, CUMULATIVE, COUNTS, N, BLOCK)
        if NG > 0:
            group = tl.load(GROUP + i, valid, 0)
            for j in tl.static_range(NG):
                tl.atomic_add(
                    GC + T * NG + j,
                    tl.sum(tl.where(valid & (group == j), z.to(tl.int32), 0)),
                    sem="relaxed",
                )
        if HAS_PRE_TRACE:
            seg = tl.load(PRE_TO_SEG + i, valid, -1)
            seg_ok = valid & (seg >= 0)
            xp = tl.load(PRE_TRACE + seg, seg_ok, 0.0) * DECAY_PRE
            tl.store(PRE_MINUS + i, xp, valid)
            if PRE_FROM_SIG:
                pre_idx = i
                if PRE_SIG_MODE == 1:
                    pre_idx = (T // HOLD) * N + i
                elif PRE_SIG_MODE == 2:
                    pre_idx = T * N + i
                pre_ev = tl.load(PRE_SIG + pre_idx, valid, 0.0)
            else:
                pre_ev = z
            tl.store(PRE_TRACE + seg, xp + GAIN_PRE * pre_ev, seg_ok)
        if HAS_POST_TRACE:
            yp = tl.load(POST_TRACE + i, valid, 0.0) * DECAY_POST
            tl.store(POST_MINUS + i, yp, valid)
            if POST_FROM_SIG:
                post_idx = i
                if POST_SIG_MODE == 1:
                    post_idx = (T // HOLD) * N + i
                elif POST_SIG_MODE == 2:
                    post_idx = T * N + i
                post_ev = tl.load(POST_SIG + post_idx, valid, 0.0)
            else:
                post_ev = z
            tl.store(POST_TRACE + i, yp + GAIN_POST * post_ev, valid)
        bad = valid & (
            (vn != vn) | (un != un) | (tl.abs(vn) > 500.0) | (tl.abs(un) > 1.0e6)
        )
        if tl.sum(bad.to(tl.int32)) > 0:
            tl.atomic_or(ERROR, 1)

    @triton.jit
    def push_packed_plastic(
        crow,
        col,
        perm,
        values,
        canon_w,
        csr_to_canon,
        x,
        active,
        cum,
        ptr,
        out,
        z_step,
        pre_minus,
        post_minus,
        a_plus,
        a_minus,
        w_min,
        w_max,
        n_in,
        n_out,
        n_iter,
        n_programs,
        a_plus_stride,
        a_minus_stride,
        w_min_stride,
        w_max_stride,
        BLOCK: tl.constexpr,
        PERMUTE: tl.constexpr,
        SPIKE_BLOCK: tl.constexpr,
        N_RECEPTOR: tl.constexpr,
        SYMMETRIC: tl.constexpr,
        UPDATE_CANON: tl.constexpr,
    ):
        pid = tl.program_id(0)
        group = pid // n_programs
        pid = pid % n_programs
        active += group * SPIKE_BLOCK
        cum += group * SPIKE_BLOCK
        n_active = tl.load(ptr + group)
        total = tl.load(cum + tl.maximum(n_active - 1, 0), mask=n_active > 0, other=0)
        lane = tl.arange(0, BLOCK).to(tl.int64)
        # Each program processes every n_programs-th block of the active edges.
        for base in range(pid.to(tl.int64) * BLOCK, total, n_programs * BLOCK):
            g = base + lane
            live = g < total
            # Find the first cumulative degree above g to skip zero-degree sources.
            lo = tl.zeros([BLOCK], dtype=tl.int32)
            hi = tl.zeros([BLOCK], dtype=tl.int32) + n_active
            for _ in range(n_iter):
                open_ = lo < hi
                mid = (lo + hi) >> 1
                c = tl.load(cum + mid, mask=open_, other=0)
                hi = tl.where(open_ & (c > g), mid, hi)
                lo = tl.where(open_ & (c <= g), mid + 1, lo)
            owner = tl.where(live, lo, 0)
            c_end = tl.load(cum + owner, mask=live, other=0)
            src = tl.load(active + owner, mask=live, other=0) % n_in
            row_end = tl.load(crow + src + 1, mask=live, other=0)
            edge = row_end.to(tl.int64) - (c_end - g)
            amp = tl.load(x + src, mask=live, other=0.0)
            dst = tl.load(col + edge, mask=live, other=0)

            if PERMUTE:
                slot = tl.load(perm + edge, mask=live, other=0)
            else:
                slot = edge
            w = tl.load(values + slot, mask=live, other=0.0)
            tl.atomic_add(out + dst, w * amp, mask=live)

            if UPDATE_CANON:
                canon_edge = tl.load(csr_to_canon + slot, mask=live, other=0)
            else:
                canon_edge = slot
            ap = tl.load(a_plus + canon_edge * a_plus_stride, mask=live, other=0.0)
            am = tl.load(a_minus + canon_edge * a_minus_stride, mask=live, other=0.0)
            if SYMMETRIC:
                plastic = live & (ap != 0.0)
            else:
                plastic = live & ((ap != 0.0) | (am != 0.0))
            post = dst // N_RECEPTOR
            zp = tl.load(z_step + post, mask=plastic, other=0.0)
            ym = tl.load(post_minus + post, mask=plastic, other=0.0)
            xm = tl.load(pre_minus + src, mask=plastic & (zp != 0.0), other=0.0)
            lo = tl.load(w_min + canon_edge * w_min_stride, mask=plastic, other=0.0)
            hi = tl.load(w_max + canon_edge * w_max_stride, mask=plastic, other=0.0)
            if SYMMETRIC:
                delta = ap * (zp * xm + amp * ym + amp * zp)
            else:
                delta = ap * zp * xm - am * amp * ym
            w_new = tl.maximum(lo, tl.minimum(hi, w + delta))
            tl.store(values + slot, w_new, mask=plastic)
            if UPDATE_CANON:
                tl.store(canon_w + canon_edge, w_new, mask=plastic)

    @triton.jit
    def post_stdp_update(
        post_ids,
        post_crow,
        post_pre,
        post_edge_id,
        post_run_id,
        canon_w,
        run_w,
        z_step,
        pre_minus,
        a_plus,
        w_min,
        w_max,
        a_plus_stride,
        w_min_stride,
        w_max_stride,
        n_post_p,
        POST_TILE: tl.constexpr,
        BLOCK: tl.constexpr,
        UPDATE_RUN: tl.constexpr,
    ):
        # Launch one program per tile of plastic posts.
        t_idx = tl.program_id(0) * POST_TILE + tl.arange(0, POST_TILE)
        t_ok = t_idx < n_post_p
        pids = tl.load(post_ids + t_idx, t_ok, 0)
        zps = tl.load(z_step + pids, t_ok, 0.0)
        if tl.sum((zps != 0.0).to(tl.int32)) == 0:
            return

        for k in range(0, POST_TILE):
            idx = tl.program_id(0) * POST_TILE + k
            if idx < n_post_p:
                p = tl.load(post_ids + idx)
                zpk = tl.load(z_step + p)
                if zpk != 0.0:
                    e0 = tl.load(post_crow + idx)
                    e1 = tl.load(post_crow + idx + 1)
                    for off in range(e0, e1, BLOCK):
                        e = off + tl.arange(0, BLOCK)
                        m = e < e1
                        pre = tl.load(post_pre + e, m, 0)
                        zpre = tl.load(z_step + pre, m, 0.0)
                        # The push kernel already updated coincident edges.
                        act = m & (zpre == 0.0)
                        eid = tl.load(post_edge_id + e, act, 0)
                        xm = tl.load(pre_minus + pre, act, 0.0)
                        ap = tl.load(a_plus + eid * a_plus_stride, act, 0.0)
                        lo = tl.load(w_min + eid * w_min_stride, act, 0.0)
                        hi = tl.load(w_max + eid * w_max_stride, act, 0.0)
                        w = tl.load(canon_w + eid, act, 0.0)
                        w_new = tl.maximum(lo, tl.minimum(hi, w + ap * zpk * xm))
                        tl.store(canon_w + eid, w_new, act)
                        if UPDATE_RUN:
                            rid = tl.load(post_run_id + e, act, 0)
                            tl.store(run_w + rid, w_new, act)

    return cell_plastic, push_packed_plastic, post_stdp_update
