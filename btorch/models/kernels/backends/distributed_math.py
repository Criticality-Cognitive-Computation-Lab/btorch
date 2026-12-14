"""Triton model fragments for the legacy distributed VISp time discretization."""

import triton
import triton.language as tl


@triton.jit
def glif3_step(
    v, a0, a1, r, x, rest, reset, threshold, tau, cm,
    k0, k1, amp0, amp1, tref, phi_v, phi_a0, phi_a1, valid,
):
    dv = tl.div_rn(-(v - rest), tau) + tl.div_rn(x + (a0 + a1), cm)
    v = v + phi_v * dv
    a0 = a0 + phi_a0 * (-k0 * a0)
    a1 = a1 + phi_a1 * (-k1 * a1)
    spike = (tl.div_rn(v - threshold, threshold - reset) >= 0) & (r == 0) & valid
    fired = spike.to(tl.float32)
    v = v - (v - reset) * fired
    a0 = a0 + amp0 * fired
    a1 = a1 + amp1 * fired
    r = tl.maximum(r + fired * tref - 0.1, 0.0)
    return v, a0, a1, r, spike


@triton.jit
def alpha_step(psc, h, phi):
    psc = psc + phi * (tl.div_rn(-psc, 5.0) + tl.div_rn(h, 5.0))
    h = h + phi * tl.div_rn(-h, 5.0)
    return psc, h
