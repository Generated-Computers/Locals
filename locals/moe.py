"""Mixture-of-experts layers with fewer kernel launches (Flint).

A Flint decode step is mostly launches, not arithmetic: one token reads 6 of
256 experts in each of 47 layers, about 0.3 GB, which an M4 Pro streams in a
millisecond, yet stock mlx-lm takes 12 ms. Per layer the router alone was
seven kernels (cast the input, cast the bf16 router weight to float32, matmul,
sigmoid, top-k, gather, normalize), and the experts' gate and up projections
two gathers of the same rows. Here:

- the router's logits are one kernel, ``router_logits``, which reads the bf16
  weight and sums in float32 across many small threadgroups (MLX's float32
  matrix-vector product took 42 us a layer, on a weight it had to cast first),
  and the choice after it (sigmoid, top-k, renormalize) another, ``route_topk``;
- gate and up become one gathered matmul, as ``fuse.py`` does for dense MLPs
  (quantization groups run along the input, so stacking outputs is exact);
- the shared expert's gate and up are fused the same way.

The experts each token gets and their weights are the stock computation's,
up to the order the k experts are summed in.
"""

from __future__ import annotations

import os
from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models.activations import swiglu

# One simdgroup per token: lane i holds experts i, i+32, ...; k rounds of a simdgroup argmax pick the experts in
# order of score (ties to the lower index, as a stable sort), then the chosen scores are renormalized to sum to 1.
# With ORDER, one threadgroup holds every token, and its threads then rank the slots (token, k) by expert: the
# expert kernels' order (expert_order) without a sort kernel of its own.
_ROUTE_SRC = """
    const uint t = thread_position_in_grid.x / 32;
    const uint lane = thread_index_in_simdgroup;
    threadgroup uint chosen[ORDER ? ORDER_ROWS * K : 1];
    if (!ORDER && t >= nrows[0]) return;
    constexpr int PER = (E + 31) / 32;
    float s[PER];
    for (int j = 0; j < PER; j++) {
        const int e = lane + 32 * j;
        const float v = 1.0f / (1.0f + metal::precise::exp(-float(logits[t * E + e])));
        s[j] = e < E ? (isnan(v) ? 0.0f : v) : -1.0f;  // (a NaN logit never beat -1: no expert won, and expert E was named)
    }
    float picked[K];
    uint which[K];
    for (int r = 0; r < K; r++) {
        float best = -1.0f;
        uint best_e = E;
        for (int j = 0; j < PER; j++) {
            const uint e = lane + 32 * j;
            if (s[j] > best) { best = s[j]; best_e = e; }
        }
        const float top = simd_max(best);
        const uint win = min(simd_min(best == top ? best_e : uint(E)), uint(E - 1));
        if (win % 32 == lane) s[win / 32] = -1.0f;
        picked[r] = top;
        which[r] = win;
    }
    if (lane == 0) {
        float total = 0.0f;
        for (int r = 0; r < K; r++) total += picked[r];
        for (int r = 0; r < K; r++) {
            inds[t * K + r] = which[r];
            weights[t * K + r] = picked[r] / total;
            if (ORDER) chosen[t * K + r] = which[r];
        }
    }
    if (ORDER) {  // (the grid is exactly the tokens' simdgroups: every thread reaches the barrier)
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint S = nrows[0] * K, i = thread_position_in_threadgroup.x;
        if (i < S) {
            const uint e = chosen[i];
            uint rank = 0;
            for (uint j = 0; j < S; j++) rank += (chosen[j] < e || (chosen[j] == e && j < i)) ? 1u : 0u;
            order[rank] = i;
        }
    }
"""

_route_kernel = None

# Router logits for a few rows: one simdgroup per expert, each lane 8 consecutive weights at a time, every row's dot
# product in float32 (the bf16 weights and activations are exact in float32, as in x.astype(f32) @ W.astype(f32).T).
# Many small threadgroups: at one row MLX's float32 matrix-vector product ran 42 us a layer against a 2 MB weight
# (the bf16 one cast to float32 first), on a handful of the GPU's cores.
_LOGITS_SRC = """
    const uint e = thread_position_in_grid.x / 32;  // (a partial last threadgroup is smaller: not its size times its index)
    const uint lane = thread_index_in_simdgroup;
    if (e >= E) return;
    const int T = nrows[0];  // at most TMAX, the register tile's size (a power of two: few kernels to compile)
    float acc[TMAX];
    for (int t = 0; t < TMAX; t++) acc[t] = 0.0f;
    const device auto* wrow = w + size_t(e) * D;
    for (uint d = lane * 8; d < D; d += 256) {
        float wv[8];
        for (int i = 0; i < 8; i++) wv[i] = float(wrow[d + i]);
        for (int t = 0; t < TMAX && t < T; t++) {
            const device auto* xr = x + size_t(t) * D + d;
            float s = 0.0f;
            for (int i = 0; i < 8; i++) s += wv[i] * float(xr[i]);
            acc[t] += s;
        }
    }
    for (int t = 0; t < TMAX && t < T; t++) {
        const float v = simd_sum(acc[t]);
        if (lane == 0) logits[t * E + e] = v;
    }
"""

_logits_kernel = None
ROUTER_MAX_ROWS = 16  # more rows (a prompt): MLX's matmul, which reads the weight once for many rows


def router_logits(x: mx.array, w: mx.array) -> mx.array:
    """float32 ``x @ w.T`` for a router: ``x`` (..., D), ``w`` (E, D), both bf16 or fp16, at most ROUTER_MAX_ROWS rows."""
    global _logits_kernel
    if _logits_kernel is None:
        _logits_kernel = mx.fast.metal_kernel(name="locals_router_logits", input_names=["x", "w", "nrows"],
                                              output_names=["logits"], source=_LOGITS_SRC)
    E, D = w.shape
    T = x.size // D
    sg = 4  # simdgroups (experts) per threadgroup: 64 threadgroups for 256 experts
    tmax = 1 << max(0, (T - 1).bit_length())
    (out,) = _logits_kernel(inputs=[x, w, mx.array([T], dtype=mx.uint32)], template=[("TMAX", tmax), ("E", E), ("D", D)],
                            grid=((E + sg - 1) // sg * sg * 32, 1, 1), threadgroup=(sg * 32, 1, 1),
                            output_shapes=[(*x.shape[:-1], E)], output_dtypes=[mx.float32])
    return out


def router(x: mx.array, w: mx.array) -> mx.array:
    """A router's float32 logits: the few-rows kernel where it applies, else the stock computation."""
    D = w.shape[1]
    if x.size // D <= ROUTER_MAX_ROWS and D % 256 == 0 and x.dtype == w.dtype and x.dtype in (mx.bfloat16, mx.float16):
        return router_logits(x, w)
    return x.astype(mx.float32) @ w.astype(mx.float32).T


ORDER_MAX_ROWS = 16  # tokens whose slots route_topk orders itself (one threadgroup of a simdgroup a token)


def route_topk(logits: mx.array, k: int, order: bool = False):
    """(experts, weights) of each row of router ``logits`` (..., E): the ``k`` largest sigmoid scores, as uint32
    expert indices and float32 weights that sum to 1. ``flint.route`` in one kernel. With ``order`` also the slots in
    the order of their experts, for experts_up/experts_down (as expert_order, up to the order of one expert's slots,
    which the kernels do not depend on)."""
    global _route_kernel
    if _route_kernel is None:
        _route_kernel = mx.fast.metal_kernel(name="locals_route_topk", input_names=["logits", "nrows"],
                                             output_names=["inds", "weights", "order"], source=_ROUTE_SRC)
    E = logits.shape[-1]
    T = logits.size // E
    fused = order and T <= ORDER_MAX_ROWS and k <= 32  # (the sort's ranks: a thread a slot, 32 a row)
    inds, weights, slots = _route_kernel(
        inputs=[logits, mx.array([T], dtype=mx.uint32)],
        template=[("E", E), ("K", k), ("ORDER", int(fused)), ("ORDER_ROWS", ORDER_MAX_ROWS)], grid=(T * 32, 1, 1),
        threadgroup=(T * 32 if fused else min(256, T * 32), 1, 1),
        output_shapes=[(*logits.shape[:-1], k)] * 2 + [(T * k if fused else 1,)],
        output_dtypes=[mx.uint32, mx.float32, mx.uint32])
    if not order:
        return inds, weights
    return inds, weights, slots if fused else expert_order(inds.reshape(-1, k))


# --- the routed experts of a few tokens -----------------------------------------------------------------------------
#
# gather_qmm, the gate/up slices, swiglu, gather_qmm, the weighted sum over the k experts, its cast and the shared
# expert's add were eight dependent kernels a layer, 70 us at one token (the weights they read take 39 us): every
# dependent launch costs about 5 us on an M4 Pro. ``experts_up`` writes swiglu(gate, up) of each (token, expert)
# pair, ``experts_down`` each pair's down projection, then their sum with the routing weights plus the shared expert.
# Both take the pairs in the order of their experts (expert_order), so rows of a batch that chose one expert read it
# once: 8 rows of Flint wrote 287 tokens/s instead of 265, 16 rows 315 instead of 288. From 4 rows the kernels are
# bound by their arithmetic as much as by the weights they read (8 rows: 15.7 ms a step, the loads alone 11.8, the
# arithmetic alone 13.7), so a simdgroup of experts_up takes 2 hidden units and a lane of experts_down 4 rows, each
# input chunk converted once for all of them, and 3-bit values become floats without int-to-float (qdot8): 14.2 ms,
# the same bits. Rounding is where the stock graph rounds: each projection to the activation dtype, swiglu's steps,
# the float32 weighted sum.
# Weights are MLX's affine format with groups of 64: a group is a little-endian bit stream of 2 * BITS 32-bit words.

_QDOT_HEADER = """
// Values 8c..8c+7 of a group as one integer: value i at bits BITS*i (3 bits: four 24-bit chunks in three words).
// A chunk kept in a register is a uint up to 4 bits and a ulong from 5 (40 to 64 bits).
template <bool WIDE> struct chunk_type { typedef uint type; };
template <> struct chunk_type<true> { typedef ulong type; };
template <int BITS>
inline ulong chunk8(const device uint32_t* wp, int c) {
    if (BITS == 4) return wp[c];
    if (BITS == 3) {
        const device uint32_t* b = wp + (c / 4) * 3;
        switch (c % 4) {
            case 0: return b[0] & 0xffffffu;
            case 1: return (b[0] >> 24) | ((b[1] & 0xffffu) << 8);
            case 2: return (b[1] >> 16) | ((b[2] & 0xffu) << 16);
            default: return b[2] >> 8;
        }
    }
    const uint bit = 8 * BITS * c, wi = bit / 32, sh = bit % 32;  // any other width: a 64-bit window
    ulong v = ulong(wp[wi]) >> sh;
    if (sh + 8 * BITS > 32) v |= ulong(wp[wi + 1]) << (32 - sh);
    return v;  // (5 to 8 bits: 40 to 64 bits, which a uint cut short)
}

// The 8 inputs of a chunk divided by 2^(BITS*i), so a value is masked in place, not shifted (as MLX's qmv does);
// a power of two scales a float exactly. BITS * 8 > 32 (5 to 8 bits) does not fit a uint: shifted there.
// 3 bits: a masked value (below 2^23) becomes a float without an int-to-float conversion, ORed into the mantissa of
// 2^23 and 2^23 subtracted (exact); value 7 (bits 21 to 23) is shifted down 3 first and its input divided by 2^18
// instead of 2^21, the same product.
template <typename T> inline void load8_(const device T* p, thread float* xv) {
    for (int i = 0; i < 8; i++) xv[i] = float(p[i]);
}
template <> inline void load8_<half>(const device half* p, thread float* xv) {
    const float4 a = float4(*((const device packed_half4*)p));
    const float4 b = float4(*((const device packed_half4*)(p + 4)));
    xv[0] = a.x; xv[1] = a.y; xv[2] = a.z; xv[3] = a.w;
    xv[4] = b.x; xv[5] = b.y; xv[6] = b.z; xv[7] = b.w;
}
template <> inline void load8_<bfloat16_t>(const device bfloat16_t* p, thread float* xv) {
    const uint4 u = *((const device packed_uint4*)p);
    xv[0] = as_type<float>(u.x << 16); xv[1] = as_type<float>(u.x & 0xffff0000u);
    xv[2] = as_type<float>(u.y << 16); xv[3] = as_type<float>(u.y & 0xffff0000u);
    xv[4] = as_type<float>(u.z << 16); xv[5] = as_type<float>(u.z & 0xffff0000u);
    xv[6] = as_type<float>(u.w << 16); xv[7] = as_type<float>(u.w & 0xffff0000u);
}

template <int BITS>
inline float qdot8(ulong v, thread const float* xs) {
    constexpr uint mask = (1u << BITS) - 1;
    float s = 0.0f;
    if (BITS == 4) {
        const uint w = uint(v), wh = w >> 12;
        for (int i = 0; i < 5; i++) s += (as_type<float>((w & (15u << (4 * i))) | 0x4B000000u) - 8388608.0f) * xs[i];
        for (int i = 5; i < 8; i++) s += (as_type<float>((wh & (15u << (4 * i - 12))) | 0x4B000000u) - 8388608.0f) * xs[i];
    } else if (BITS == 3) {
        const uint w = uint(v);
        for (int i = 0; i < 7; i++) s += (as_type<float>((w & (7u << (3 * i))) | 0x4B000000u) - 8388608.0f) * xs[i];
        s += (as_type<float>(((w >> 3) & (7u << 18)) | 0x4B000000u) - 8388608.0f) * xs[7];
    } else if (BITS * 8 <= 32) {
        const uint w = uint(v);
        for (int i = 0; i < 8; i++) s += float(w & (mask << (BITS * i))) * xs[i];
    } else {
        for (int i = 0; i < 8; i++) s += float(uint(v >> (BITS * i)) & mask) * xs[i];
    }
    return s;
}

template <int BITS>
inline void prescale8(thread float* xs) {
    if (BITS == 4) {
        for (int i = 1; i < 5; i++) xs[i] *= 1.0f / float(1u << (4 * i));
        for (int i = 5; i < 8; i++) xs[i] *= 1.0f / float(1u << (4 * i - 12));
    } else if (BITS == 3) {
        for (int i = 1; i < 7; i++) xs[i] *= 1.0f / float(1u << (3 * i));
        xs[7] *= 1.0f / float(1u << 18);
    } else if (BITS * 8 <= 32) {
        for (int i = 1; i < 8; i++) xs[i] *= 1.0f / float(1u << (BITS * i));
    }
}
"""

# The slots (token, k) sorted by expert (expert_order): the simdgroup at the start of each run of one expert loads its
# weight words once and serves every slot of the run (rows sharing an expert read it once); the others return at
# once. One simdgroup per (slot in that order, R hidden units), a lane per group of 64 inputs (D <= 2048): each chunk
# of the input is converted and prescaled once for the R units' gate and up rows.
_UP_SRC = """
    constexpr int NG = D / 64, WPG = 2 * BITS;
    constexpr uint ROWW = NG * WPG, NB = I / R;
    const uint sgid = thread_position_in_grid.x / 32;  // (a partial last threadgroup is smaller: not its size times its index)
    const uint lane = thread_index_in_simdgroup;
    const uint S = nslots[0];
    const uint j0 = (sgid % NB) * R, p = sgid / NB;
    if (p >= S || lane >= NG) return;
    const uint e = inds[order[p]];
    if (p > 0 && inds[order[p - 1]] == e) return;  // not its run's first slot: that one's simdgroup serves it
    uint q_end = p + 1;
    while (q_end < S && inds[order[q_end]] == e) q_end++;
    const uint g = lane;
    const size_t row0 = size_t(EB) * 2 * I + j0;  // the units' gate rows; their up rows are I further
    typename chunk_type<(BITS * 8 > 32)>::type wg[R][8], wu[R][8];
    float sg[R], bg[R], su[R], bu[R];
    for (int r = 0; r < R; r++) {
        for (int c = 0; c < 8; c++) {
            wg[r][c] = chunk8<BITS>(WB + (row0 + r) * ROWW + g * WPG, c);
            wu[r][c] = chunk8<BITS>(WB + (row0 + r + I) * ROWW + g * WPG, c);
        }
        sg[r] = float(SB[(row0 + r) * NG + g]);
        bg[r] = float(BB[(row0 + r) * NG + g]);
        su[r] = float(SB[(row0 + r + I) * NG + g]);
        bu[r] = float(BB[(row0 + r + I) * NG + g]);
    }
    for (uint q = p; q < q_end; q++) {
        const uint slot = order[q], t = slot / K;
        const device T* xr = x + size_t(t) * D + g * 64;
        float qg[R], qu[R], xs = 0.0f;
        for (int r = 0; r < R; r++) { qg[r] = 0.0f; qu[r] = 0.0f; }
        for (int c = 0; c < 8; c++) {
            float xv[8];
            load8_<T>(xr + c * 8, xv);
            xs += ((xv[0] + xv[1]) + (xv[2] + xv[3])) + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
            prescale8<BITS>(xv);
            for (int r = 0; r < R; r++) {
                qg[r] += qdot8<BITS>(wg[r][c], xv);
                qu[r] += qdot8<BITS>(wu[r][c], xv);
            }
        }
        for (int r = 0; r < R; r++) {  // (one group a lane: the simd_sum is each row's whole sum)
            const T gt = T(simd_sum(sg[r] * qg[r] + bg[r] * xs)), ut = T(simd_sum(su[r] * qu[r] + bu[r] * xs));
            if (lane == 0) {
                const T sig = T(1.0f / (1.0f + metal::exp(-float(gt))));
                const T act = T(float(gt) * float(sig));
                h[size_t(slot) * I + j0 + r] = T(float(act) * float(ut));
            }
        }
    }
"""

# One simdgroup per (slot in expert order, 32 / (I / 64) * R output rows): a lane takes one of a row's I / 64 groups in
# R rows, the run's weight words loaded once, each chunk of h converted and prescaled once for the R rows. Each slot's
# down projection, rounded to T as gather_qmm rounds it, goes to ``ys``, and _COMBINE_SRC sums each token's slots in
# their order with the routing weights (float32), plus the shared expert.
_DOWN_SRC = """
    constexpr int NG = I / 64, WPG = 2 * BITS, RPS = 32 / NG;
    constexpr uint ROWW = NG * WPG, ROWS = RPS * R;
    const uint sgid = thread_position_in_grid.x / 32;
    const uint lane = thread_index_in_simdgroup;
    const uint S = nslots[0];
    const uint rb = sgid % (D / ROWS), p = sgid / (D / ROWS);
    const uint g = lane % NG, row0 = rb * ROWS + lane / NG;  // this lane's rows: row0 + r * RPS
    if (p >= S) return;
    const uint e = inds[order[p]];
    if (p > 0 && inds[order[p - 1]] == e) return;
    uint q_end = p + 1;
    while (q_end < S && inds[order[q_end]] == e) q_end++;
    typename chunk_type<(BITS * 8 > 32)>::type wd[R][8];
    float sc[R], bi[R];
    for (int r = 0; r < R; r++) {
        const size_t wrow = size_t(EB) * D + row0 + r * RPS;
        const device uint32_t* wp = WB + wrow * ROWW + g * WPG;
        for (int c = 0; c < 8; c++) wd[r][c] = chunk8<BITS>(wp, c);
        sc[r] = float(SB[wrow * NG + g]);
        bi[r] = float(BB[wrow * NG + g]);
    }
    for (uint q = p; q < q_end; q++) {
        const uint slot = order[q];
        const device T* hr = h + size_t(slot) * I + g * 64;
        float qv[R], xs = 0.0f;
        for (int r = 0; r < R; r++) qv[r] = 0.0f;
        for (int c = 0; c < 8; c++) {
            float xv[8];
            load8_<T>(hr + c * 8, xv);
            xs += ((xv[0] + xv[1]) + (xv[2] + xv[3])) + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
            prescale8<BITS>(xv);
            for (int r = 0; r < R; r++) qv[r] += qdot8<BITS>(wd[r][c], xv);
        }
        for (int r = 0; r < R; r++) {
            float pv = sc[r] * qv[r] + bi[r] * xs;
            for (uint off = NG / 2; off > 0; off /= 2) pv += simd_shuffle_xor(pv, off);
            if (g == 0) ys[size_t(slot) * D + row0 + r * RPS] = T(pv);
        }
    }
"""

# The two kernels above for sizes they do not split evenly (Qwen4 only: Qwen3.8-Flash-Next's experts read 2,560
# inputs, 40 groups of 64 where a simdgroup has 32 lanes, and their down projection 640, 10 groups, not a power of
# two). A lane takes CPL chunks of 8 inputs in a row, whichever groups they are in (each chunk's sum by its group's
# scale and bias), so the lanes are all at work: experts_up 32 lanes of D / 256 chunks, experts_down LPR lanes a row
# (a power of two) of I / 8 / LPR chunks.
_UP_WIDE_SRC = """
    constexpr int NG = D / 64, WPG = 2 * BITS, CPL = D / 256;
    constexpr uint ROWW = NG * WPG, NB = I / R;
    const uint sgid = thread_position_in_grid.x / 32;
    const uint lane = thread_index_in_simdgroup;
    const uint S = nslots[0];
    const uint j0 = (sgid % NB) * R, p = sgid / NB;
    if (p >= S) return;
    const uint e = inds[order[p]];
    if (p > 0 && inds[order[p - 1]] == e) return;  // not its run's first slot: that one's simdgroup serves it
    uint q_end = p + 1;
    while (q_end < S && inds[order[q_end]] == e) q_end++;
    const uint c0 = lane * CPL;
    const size_t row0 = size_t(EB) * 2 * I + j0;  // the units' gate rows; their up rows are I further
    typename chunk_type<(BITS * 8 > 32)>::type wg[R][CPL], wu[R][CPL];
    float sg[R][CPL], bg[R][CPL], su[R][CPL], bu[R][CPL];
    for (int r = 0; r < R; r++) {
        for (int c = 0; c < CPL; c++) {
            const uint g = (c0 + c) / 8, cg = (c0 + c) % 8;
            wg[r][c] = chunk8<BITS>(WB + (row0 + r) * ROWW + g * WPG, cg);
            wu[r][c] = chunk8<BITS>(WB + (row0 + r + I) * ROWW + g * WPG, cg);
            sg[r][c] = float(SB[(row0 + r) * NG + g]);
            bg[r][c] = float(BB[(row0 + r) * NG + g]);
            su[r][c] = float(SB[(row0 + r + I) * NG + g]);
            bu[r][c] = float(BB[(row0 + r + I) * NG + g]);
        }
    }
    for (uint q = p; q < q_end; q++) {
        const uint slot = order[q], t = slot / K;
        const device T* xr = x + size_t(t) * D + c0 * 8;
        float qg[R], qu[R];
        for (int r = 0; r < R; r++) { qg[r] = 0.0f; qu[r] = 0.0f; }
        for (int c = 0; c < CPL; c++) {
            float xv[8], xs = 0.0f;
            for (int i = 0; i < 8; i++) { xv[i] = float(xr[c * 8 + i]); xs += xv[i]; }
            prescale8<BITS>(xv);
            for (int r = 0; r < R; r++) {
                qg[r] += sg[r][c] * qdot8<BITS>(wg[r][c], xv) + bg[r][c] * xs;
                qu[r] += su[r][c] * qdot8<BITS>(wu[r][c], xv) + bu[r][c] * xs;
            }
        }
        for (int r = 0; r < R; r++) {
            const T gt = T(simd_sum(qg[r])), ut = T(simd_sum(qu[r]));
            if (lane == 0) {
                const T sig = T(1.0f / (1.0f + metal::exp(-float(gt))));
                const T act = T(float(gt) * float(sig));
                h[size_t(slot) * I + j0 + r] = T(float(act) * float(ut));
            }
        }
    }
"""

_DOWN_WIDE_SRC = """
    constexpr int NG = I / 64, WPG = 2 * BITS, RPS = 32 / LPR, CPL = I / 8 / LPR;
    constexpr uint ROWW = NG * WPG, ROWS = RPS * R;
    const uint sgid = thread_position_in_grid.x / 32;
    const uint lane = thread_index_in_simdgroup;
    const uint S = nslots[0];
    const uint rb = sgid % (D / ROWS), p = sgid / (D / ROWS);
    const uint part = lane % LPR, row0 = rb * ROWS + lane / LPR;  // this lane's rows: row0 + r * RPS
    if (p >= S) return;
    const uint e = inds[order[p]];
    if (p > 0 && inds[order[p - 1]] == e) return;
    uint q_end = p + 1;
    while (q_end < S && inds[order[q_end]] == e) q_end++;
    const uint c0 = part * CPL;
    typename chunk_type<(BITS * 8 > 32)>::type wd[R][CPL];
    float sc[R][CPL], bi[R][CPL];
    for (int r = 0; r < R; r++) {
        const size_t wrow = size_t(EB) * D + row0 + r * RPS;
        for (int c = 0; c < CPL; c++) {
            const uint g = (c0 + c) / 8;
            wd[r][c] = chunk8<BITS>(WB + wrow * ROWW + g * WPG, (c0 + c) % 8);
            sc[r][c] = float(SB[wrow * NG + g]);
            bi[r][c] = float(BB[wrow * NG + g]);
        }
    }
    for (uint q = p; q < q_end; q++) {
        const uint slot = order[q];
        const device T* hr = h + size_t(slot) * I + c0 * 8;
        float qv[R];
        for (int r = 0; r < R; r++) qv[r] = 0.0f;
        for (int c = 0; c < CPL; c++) {
            float xv[8], xs = 0.0f;
            for (int i = 0; i < 8; i++) { xv[i] = float(hr[c * 8 + i]); xs += xv[i]; }
            prescale8<BITS>(xv);
            for (int r = 0; r < R; r++) qv[r] += sc[r][c] * qdot8<BITS>(wd[r][c], xv) + bi[r][c] * xs;
        }
        for (int r = 0; r < R; r++) {
            float pv = qv[r];
            for (uint off = LPR / 2; off > 0; off /= 2) pv += simd_shuffle_xor(pv, off);
            if (part == 0) ys[size_t(slot) * D + row0 + r * RPS] = T(pv);
        }
    }
"""

_COMBINE_SRC = """
    const uint i = thread_position_in_grid.x;
    const uint t = i / D, row = i % D;
    if (t >= ntok[0]) return;
    float acc = 0.0f;
    for (int k = 0; k < K; k++) acc += float(ys[size_t(t * K + k) * D + row]) * weights[t * K + k];
    T yv = T(acc);
    if (HAS_SHARED) yv = T(float(yv) + float(shared[size_t(t) * D + row]));
    if (HAS_RES) yv = T(float(res[size_t(t) * D + row]) + float(yv));  // the layer's residual add, as h + mlp(...)
    y[size_t(t) * D + row] = yv;
"""

# The combine, the layer's residual add and the next layer's input norm in one kernel: a threadgroup per token, laid
# out as norm_kernel.add_rms (MLX's RMS norm), so its two outputs are the bits of the combine and of rms_norm.
_COMBINE_NORM_SRC = """
    constexpr int N_READS = 4;
    threadgroup float local_inv_mean[1];
    threadgroup float local_sums[32];
    const uint t = threadgroup_position_in_grid.x;
    const uint lid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    T hv[N_READS];
    float sq = 0;
    for (int i = 0; i < N_READS; i++) {
        const uint row = lid * N_READS + i;
        float acc = 0.0f;
        for (int k = 0; k < K; k++) acc += float(ys[size_t(t * K + k) * D + row]) * weights[t * K + k];
        T yv = T(acc);
        if (HAS_SHARED) yv = T(float(yv) + float(shared[size_t(t) * D + row]));
        yv = T(float(res[size_t(t) * D + row]) + float(yv));
        y[size_t(t) * D + row] = yv;
        hv[i] = yv;
        float xi = hv[i];
        sq += xi * xi;
    }
    sq = simd_sum(sq);
    if (sg == 0) local_sums[lane] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) local_sums[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        sq = simd_sum(local_sums[lane]);
        if (lane == 0) local_inv_mean[0] = metal::precise::rsqrt(sq / D + __EPS__);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < N_READS; i++) {
        const uint row = lid * N_READS + i;
        n[size_t(t) * D + row] = nw[row] * static_cast<T>(hv[i] * local_inv_mean[0]);
    }
"""

# Where the expert kernels read an expert's weights: the stacked experts', or (Qwen4 only: ``extra``) a block's shared
# expert's own arrays for the slots whose index is the number of experts, so the shared expert is one more slot of
# the same two launches where it was two products and an activation of its own (seven operations of a layer's 34).
_ONE_STACK = "#define WB w\n#define SB scales\n#define BB biases\n#define EB e\n"
_AND_SHARED = ("#define WB (e >= NE ? sw : w)\n#define SB (e >= NE ? ss : scales)\n#define BB (e >= NE ? sb : biases)\n"
               "#define EB (e >= NE ? 0u : e)\n")
_up_kernel = _down_kernel = _combine_kernel = _up_wide_kernel = _down_wide_kernel = _up_compact_kernel = _down_compact_kernel = None
_shared_kernels: dict = {}


def _with_shared(name: str, source: str, x: str, out: str):
    """The kernel ``source`` with a shared expert's arrays as inputs (made once)."""
    if name not in _shared_kernels:
        _shared_kernels[name] = mx.fast.metal_kernel(
            name="locals_experts_" + name + "_shared", input_names=[x, "inds", "order", "w", "scales", "biases", "nslots", "sw", "ss", "sb"],
            output_names=[out], source=source, header=_QDOT_HEADER + _AND_SHARED)
    return _shared_kernels[name]


def shared_fits(x: mx.array, gate_up, down, shared_gate_up, shared_down) -> bool:
    """(Qwen4 only) whether a block's shared expert can be a slot of its routed experts' kernels: the same sizes and
    quantization as an expert's (its gate and up one projection, as theirs)."""
    def same(a, b):
        return (a.bits == b.bits and a.group_size == b.group_size == 64 and getattr(a, "mode", "affine") == "affine"
                and a.get("biases") is not None and "bias" not in a and tuple(a["weight"].shape) == tuple(b["weight"].shape[1:])
                and a["scales"].dtype == x.dtype)
    return same(shared_gate_up, gate_up) and same(shared_down, down)
_combine_norm_kernels: dict = {}
USE_EXPERT_KERNELS = os.environ.get("LOCALS_EXPERT_KERNELS", "1") != "0"
EXPERT_MAX_ROWS = 16  # more tokens (a prompt): gather_qmm, sorted, reads each expert once for all its tokens
# From this many tokens a simdgroup of experts_up takes 2 hidden units and a lane of experts_down 4 output rows; fewer
# tokens have too few simdgroups to spread over the GPU that way.
EXPERT_ROWS_FROM = 4
EXPERT_COMPACT_FROM = 5  # from 5 rows (40+ slots), compact unique-expert runs with 128-bit uint4 4-bit weight loads

_UP_COMPACT4_SRC = """
    #define UNROLL_MOE _Pragma("clang loop unroll(full)")
    constexpr int NG = D / 64, ROWW = NG * 8;
    const uint sgid = thread_position_in_grid.x / 32;
    const uint lane = thread_index_in_simdgroup;
    const uint u = sgid / I, j0 = sgid % I;
    if (u >= n_uniq[0] || lane >= NG) return;
    const uint p = run_p[u], q_end = run_end[u];
    const uint e = inds[order[p]];
    const size_t row0 = size_t(e) * 2 * I + j0;
    const device uint32_t* wpg = w + row0 * ROWW + lane * 8;
    const device uint32_t* wpu = w + (row0 + I) * ROWW + lane * 8;
    const uint4 wg0 = *((const device packed_uint4*)(wpg + 0));
    const uint4 wg1 = *((const device packed_uint4*)(wpg + 4));
    const uint4 wu0 = *((const device packed_uint4*)(wpu + 0));
    const uint4 wu1 = *((const device packed_uint4*)(wpu + 4));
    const float sg = float(scales[row0 * NG + lane]), bg = float(biases[row0 * NG + lane]);
    const float su = float(scales[(row0 + I) * NG + lane]), bu = float(biases[(row0 + I) * NG + lane]);
    const uint gws[8] = {wg0.x, wg0.y, wg0.z, wg0.w, wg1.x, wg1.y, wg1.z, wg1.w};
    const uint uws[8] = {wu0.x, wu0.y, wu0.z, wu0.w, wu1.x, wu1.y, wu1.z, wu1.w};

    for (uint q = p; q < q_end; q++) {
        const uint slot = order[q], t = slot / K;
        const device T* xr = x + size_t(t) * D + lane * 64;
        float qg = 0.0f, qu = 0.0f, xs = 0.0f;
        UNROLL_MOE for (int c = 0; c < 8; c++) {
            float xv[8];
            load8_<T>(xr + c * 8, xv);
            xs += ((xv[0] + xv[1]) + (xv[2] + xv[3])) + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
            prescale8<4>(xv);
            qg += qdot8<4>(gws[c], xv);
            qu += qdot8<4>(uws[c], xv);
        }
        const T gt = T(simd_sum(sg * qg + bg * xs)), ut = T(simd_sum(su * qu + bu * xs));
        if (lane == 0) {
            const T sig = T(1.0f / (1.0f + metal::exp(-float(gt))));
            const T act = T(float(gt) * float(sig));
            h[size_t(slot) * I + j0] = T(float(act) * float(ut));
        }
    }
    #undef UNROLL_MOE
"""

_DOWN_COMPACT4_SRC = """
    #define UNROLL_MOE _Pragma("clang loop unroll(full)")
    constexpr int NG = I / 64, RPS = 32 / NG, ROWW = NG * 8;
    const uint sgid = thread_position_in_grid.x / 32;
    const uint lane = thread_index_in_simdgroup;
    const uint u = sgid / (D / RPS), rb = sgid % (D / RPS);
    const uint g = lane % NG, row0 = rb * RPS + lane / NG;
    if (u >= n_uniq[0]) return;
    const uint p = run_p[u], q_end = run_end[u];
    const uint e = inds[order[p]];
    const size_t wrow = size_t(e) * D + row0;
    const device uint32_t* wp = w + wrow * ROWW + g * 8;
    const uint4 wd0 = *((const device packed_uint4*)(wp + 0));
    const uint4 wd1 = *((const device packed_uint4*)(wp + 4));
    const float sc = float(scales[wrow * NG + g]), bi = float(biases[wrow * NG + g]);
    const uint dws[8] = {wd0.x, wd0.y, wd0.z, wd0.w, wd1.x, wd1.y, wd1.z, wd1.w};

    for (uint q = p; q < q_end; q++) {
        const uint slot = order[q];
        const device T* hr = h + size_t(slot) * I + g * 64;
        float qv = 0.0f, xs = 0.0f;
        UNROLL_MOE for (int c = 0; c < 8; c++) {
            float xv[8];
            load8_<T>(hr + c * 8, xv);
            xs += ((xv[0] + xv[1]) + (xv[2] + xv[3])) + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
            prescale8<4>(xv);
            qv += qdot8<4>(dws[c], xv);
        }
        float pv = sc * qv + bi * xs;
        for (uint off = NG / 2; off > 0; off /= 2) pv += simd_shuffle_xor(pv, off);
        if (g == 0) ys[size_t(slot) * D + row0] = T(pv);
    }
    #undef UNROLL_MOE
"""


def experts_compact_4bit(x: mx.array, inds: mx.array, order: mx.array, run_p: mx.array, run_end: mx.array,
                         n_uniq: mx.array, gate_up, down) -> mx.array:
    """Bit-exact compact unique-expert 4-bit routed MLP (gate_up + swiglu + down -> raw (S, D)) for R >= 5 rows."""
    global _up_compact_kernel, _down_compact_kernel
    if _up_compact_kernel is None:
        _up_compact_kernel = mx.fast.metal_kernel(
            name="locals_experts_up_compact4",
            input_names=["x", "inds", "order", "w", "scales", "biases", "run_p", "run_end", "n_uniq"],
            output_names=["h"], source=_UP_COMPACT4_SRC, header=_QDOT_HEADER)
        _down_compact_kernel = mx.fast.metal_kernel(
            name="locals_experts_down_compact4",
            input_names=["h", "inds", "order", "w", "scales", "biases", "run_p", "run_end", "n_uniq"],
            output_names=["ys"], source=_DOWN_COMPACT4_SRC, header=_QDOT_HEADER)
    T_, D = x.shape
    K = inds.shape[-1]
    I = gate_up["weight"].shape[1] // 2
    S = T_ * K
    rps = 32 // (I // 64)
    flat_inds = inds.reshape(-1)
    wu, su, bu = _experts_buffers(gate_up)
    wd, sd, bd = _experts_buffers(down)
    (h,) = _up_compact_kernel(
        inputs=[x, flat_inds, order, wu, su, bu, run_p, run_end, n_uniq],
        template=[("T", x.dtype), ("D", D), ("I", I), ("K", K)],
        grid=(S * I * 32, 1, 1), threadgroup=(128, 1, 1), output_shapes=[(S, I)], output_dtypes=[x.dtype])
    (ys,) = _down_compact_kernel(
        inputs=[h, flat_inds, order, wd, sd, bd, run_p, run_end, n_uniq],
        template=[("T", x.dtype), ("D", D), ("I", I), ("K", K)],
        grid=(S * (D // rps) * 32, 1, 1), threadgroup=(128, 1, 1), output_shapes=[(S, D)], output_dtypes=[x.dtype])
    return ys


def _up_wide(D: int) -> bool:
    """(Qwen4 only) whether experts_up takes an input of ``D`` in its wide kernel: more than 32 groups of 64."""
    return D // 64 > 32 and D % 256 == 0 and D // 256 <= 16


def _down_lanes(I: int, D: int) -> int:
    """(Qwen4 only) the lanes a row of experts_down's wide kernel takes for an input of ``I`` that is not a power of
    two of groups (or more than 32): the largest power of two that splits its chunks of 8 evenly; 0 where the
    plain kernel takes it, or neither does."""
    ng = I // 64
    if I % 64 or (0 < ng <= 32 and ng & (ng - 1) == 0):
        return 0
    lanes = next((n for n in (32, 16, 8, 4) if (I // 8) % n == 0), 0)
    return lanes if lanes and I // 8 // lanes <= 16 and D % (32 // lanes) == 0 else 0


def experts_fit(x: mx.array, gate_up, down, wide: bool = False) -> bool:
    """Whether experts_up/experts_down take these: few rows of a 16-bit dtype, affine groups of 64, input sizes the
    kernels split evenly (the input in at most 32 groups, one a lane; the down projection's in at most 32, a power
    of 2). ``wide`` (Qwen4 only): also the sizes their wide kernels take."""
    D, I = x.shape[-1], down.input_dims
    ng = I // 64
    return (x.size // D <= EXPERT_MAX_ROWS and x.dtype in (mx.bfloat16, mx.float16)
            and all(m.group_size == 64 and m.mode == "affine" and m.get("biases") is not None and m.bits in (2, 3, 4, 5, 6, 8)
                    for m in (gate_up, down))
            and D % 64 == 0 and (D // 64 <= 32 or (wide and _up_wide(D))) and I % 64 == 0
            and ((0 < ng <= 32 and ng & (ng - 1) == 0 and D % (32 // ng) == 0) or (wide and _down_lanes(I, D) > 0)) and I % 2 == 0
            and gate_up["scales"].dtype == x.dtype and down["scales"].dtype == x.dtype)


def _experts_buffers(q):
    """(weight, scales, biases) of ``q``'s first expert, views of their buffers, for a kernel that reads the experts
    ``inds`` names from those buffers. MLX commits a command buffer once its inputs pass MLX_MAX_MB_PER_BUFFER (50 MB
    on an M4 Pro), counting each input at its size; a layer's whole expert tensors (Flint's: 350 MB, of which a token
    reads 8) made that every expert kernel, about 94 commits a step: 10.2 ms a Flint step, 8.75 with the views (the
    same tokens). Kept on ``q`` while its arrays are the same (a view made each call is a graph node each call)."""
    src = (q["weight"], q["scales"], q["biases"])
    c = getattr(q, "_one_expert", None)
    if c is not None and c[0] is src[0] and c[1] is src[1] and c[2] is src[2]:
        return c[3:]
    views = tuple(a[:1] for a in src)
    mx.eval(views)
    try:
        object.__setattr__(q, "_one_expert", src + views)  # (not a parameter: outside the module's mapping)
    except AttributeError:
        pass
    return views


def expert_order(inds: mx.array) -> mx.array:
    """The slots of ``inds`` (T, K), flattened, in the order of their experts (a token's own k are distinct: one token
    needs no sort)."""
    flat = inds.reshape(-1)
    if inds.shape[0] == 1:
        return mx.arange(flat.size, dtype=mx.uint32)
    return mx.argsort(flat).astype(mx.uint32)


def experts_up(x: mx.array, inds: mx.array, gate_up, order: Optional[mx.array] = None, r: Optional[int] = None,
               extra=None) -> mx.array:
    """swiglu(gate, up) of each token for each of its experts: ``x`` (T, D), ``inds`` (T, K) -> (T * K, I). Rows that
    share an expert read it once (``order``: expert_order(inds)): at 8 and 16 rows of Flint's routing 10 to 12% faster
    than a simdgroup a slot, at one row 2%. ``r`` hidden units a simdgroup (default: 2 from EXPERT_ROWS_FROM tokens)
    give the same bits."""
    global _up_kernel, _up_wide_kernel
    if _up_kernel is None:
        _up_kernel = mx.fast.metal_kernel(name="locals_experts_up_units",
                                          input_names=["x", "inds", "order", "w", "scales", "biases", "nslots"],
                                          output_names=["h"], source=_UP_SRC, header=_QDOT_HEADER + _ONE_STACK)
    T_, D = x.shape
    K = inds.shape[-1]
    I = gate_up["weight"].shape[1] // 2
    S = T_ * K
    # (the wide kernel's lanes each take D / 256 chunks already: 2 units a simdgroup measured 4% slower at 4 rows)
    r = r or (2 if T_ >= EXPERT_ROWS_FROM and D // 64 <= 32 else 1)
    order = expert_order(inds) if order is None else order
    w, sc, bi = _experts_buffers(gate_up)
    kernel = _up_kernel
    if D // 64 > 32:  # (Qwen4 only: experts_fit(wide=True) let these in)
        if _up_wide_kernel is None:
            _up_wide_kernel = mx.fast.metal_kernel(name="locals_experts_up_wide",
                                                   input_names=["x", "inds", "order", "w", "scales", "biases", "nslots"],
                                                   output_names=["h"], source=_UP_WIDE_SRC, header=_QDOT_HEADER + _ONE_STACK)
        kernel = _up_wide_kernel
    inputs, template = [x, inds.reshape(-1), order, w, sc, bi, mx.array([S], dtype=mx.uint32)], [
        ("T", x.dtype), ("BITS", gate_up.bits), ("D", D), ("I", I), ("K", K), ("R", r)]
    if extra is not None:  # (Qwen4 only: the slots whose index is the number of experts read ``extra``, the shared expert's)
        wide = D // 64 > 32
        kernel = _with_shared("up_wide" if wide else "up_units", _UP_WIDE_SRC if wide else _UP_SRC, "x", "h")
        inputs, template = inputs + [extra["weight"], extra["scales"], extra["biases"]], template + [("NE", gate_up["weight"].shape[0])]
    (h,) = kernel(inputs=inputs, template=template, grid=(S * (I // r) * 32, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(S, I)],
                  output_dtypes=[x.dtype])
    return h


def experts_down(h: mx.array, inds: mx.array, weights: mx.array, down, shared=None, order: Optional[mx.array] = None,
                 r: Optional[int] = None, residual=None, norm=None, raw: bool = False, extra=None):
    """sum_k weights[t, k] * down_{inds[t, k]}(h[t, k]) (+ ``shared``) (+ ``residual``, added last as the decoder layer
    adds it): ``h`` (T * K, I) -> (T, D). Each slot's projection (rows sharing an expert read it once), then a combine
    that sums a token's slots in their order. ``r`` output rows a lane (default: 4 from EXPERT_ROWS_FROM tokens) give
    the same bits. With ``residual`` and ``norm`` (an RMSNorm, the next layer's input norm): (that sum, its norm).
    ``raw`` (Qwen4 only, whose combine is its own: qwen4_fast.py): each slot's projection (T * K, D), not combined."""
    global _down_kernel, _combine_kernel
    if _down_kernel is None:
        _down_kernel = mx.fast.metal_kernel(name="locals_experts_down_rows",
                                            input_names=["h", "inds", "order", "w", "scales", "biases", "nslots"],
                                            output_names=["ys"], source=_DOWN_SRC, header=_QDOT_HEADER + _ONE_STACK)
        _combine_kernel = mx.fast.metal_kernel(name="locals_experts_combine",
                                               input_names=["ys", "weights", "shared", "res", "ntok"],
                                               output_names=["y"], source=_COMBINE_SRC)
    NT, K = inds.shape
    D, I = down["weight"].shape[1], h.shape[-1]
    S = NT * K
    lanes = _down_lanes(I, D)  # (Qwen4 only, nonzero: experts_fit(wide=True) let these in)
    rps = 32 // (lanes or I // 64)
    r = r or (4 if NT >= EXPERT_ROWS_FROM and D % (4 * rps) == 0 else 1)
    order = expert_order(inds) if order is None else order
    w, sc, bi = _experts_buffers(down)
    kernel, template = _down_kernel, [("T", h.dtype), ("BITS", down.bits), ("D", D), ("I", I), ("K", K), ("R", r)]
    if lanes:
        global _down_wide_kernel
        if _down_wide_kernel is None:
            _down_wide_kernel = mx.fast.metal_kernel(name="locals_experts_down_wide",
                                                     input_names=["h", "inds", "order", "w", "scales", "biases", "nslots"],
                                                     output_names=["ys"], source=_DOWN_WIDE_SRC, header=_QDOT_HEADER + _ONE_STACK)
        kernel, template = _down_wide_kernel, template + [("LPR", lanes)]
    inputs = [h, inds.reshape(-1), order, w, sc, bi, mx.array([S], dtype=mx.uint32)]
    if extra is not None:  # (Qwen4 only: as experts_up's)
        kernel = _with_shared("down_wide" if lanes else "down_rows", _DOWN_WIDE_SRC if lanes else _DOWN_SRC, "h", "ys")
        inputs, template = inputs + [extra["weight"], extra["scales"], extra["biases"]], template + [("NE", down["weight"].shape[0])]
    (ys,) = kernel(inputs=inputs, template=template, grid=(S * (D // (rps * r)) * 32, 1, 1), threadgroup=(128, 1, 1),
                   output_shapes=[(S, D)], output_dtypes=[h.dtype])
    if raw:
        return ys
    has, res = shared is not None, residual is not None
    none = mx.zeros((1,), dtype=h.dtype)
    if res and norm is not None:
        from .norm_kernel import supported

        if supported(D):
            eps = float(norm.eps)
            kern = _combine_norm_kernels.get(eps)
            if kern is None:
                kern = _combine_norm_kernels[eps] = mx.fast.metal_kernel(
                    name="locals_experts_combine_norm_%d" % len(_combine_norm_kernels),
                    input_names=["ys", "weights", "shared", "res", "nw"], output_names=["y", "n"],
                    source=_COMBINE_NORM_SRC.replace("__EPS__", "%.9ef" % eps))
            y, n = kern(inputs=[ys, weights.astype(mx.float32), shared if has else none, residual, norm.weight],
                        template=[("T", h.dtype), ("D", D), ("K", K), ("HAS_SHARED", int(has))],
                        grid=(NT * (D // 4), 1, 1), threadgroup=(D // 4, 1, 1), output_shapes=[(NT, D)] * 2,
                        output_dtypes=[h.dtype] * 2)
            return y, n
    (y,) = _combine_kernel(inputs=[ys, weights.astype(mx.float32), shared if has else none, residual if res else none,
                                   mx.array([NT], dtype=mx.uint32)],
                           template=[("T", h.dtype), ("D", D), ("K", K), ("HAS_SHARED", int(has)), ("HAS_RES", int(res))],
                           grid=(NT * D, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(NT, D)], output_dtypes=[h.dtype])
    return y if norm is None else (y, norm(y))


def _concat_switch(mods):
    """One QuantizedSwitchLinear for ``mods`` stacked along each expert's output (the same quantization)."""
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear

    first = mods[0]
    if any(not isinstance(m, QuantizedSwitchLinear) for m in mods) or len({(m.bits, m.group_size, m.mode) for m in mods}) != 1:
        raise ValueError("expert projections with different quantization do not fuse")
    if any(m.get("biases") is None or "bias" in m or m.get("global_scale") is not None for m in mods):
        raise ValueError("only affine expert projections without a bias fuse")
    q = QuantizedSwitchLinear.__new__(QuantizedSwitchLinear)  # (the constructor quantizes random weights)
    nn.Module.__init__(q)
    q.group_size, q.bits, q.mode = first.group_size, first.bits, first.mode
    q.weight = mx.concatenate([m["weight"] for m in mods], axis=1)
    q.scales = mx.concatenate([m["scales"] for m in mods], axis=1)
    q.biases = mx.concatenate([m["biases"] for m in mods], axis=1)
    q.global_scale = None
    q.freeze()
    return q


class FusedSwitchGLU(nn.Module):
    """SwitchGLU with gate and up as one gathered matmul."""

    def __call__(self, x, indices) -> mx.array:
        from mlx_lm.models.switch_layers import _gather_sort, _scatter_unsort

        x = mx.expand_dims(x, (-2, -3))
        indices = mx.stop_gradient(indices)
        do_sort = indices.size >= 64  # as SwitchGLU: many tokens read the experts in order
        idx, inv_order = indices, None
        if do_sort:
            x, idx, inv_order = _gather_sort(x, indices)
        gu = self.gate_up_proj(x, idx, sorted_indices=do_sort)
        x = self.down_proj(swiglu(gu[..., : self.hidden], gu[..., self.hidden :]), idx, sorted_indices=do_sort)
        if do_sort:
            x = _scatter_unsort(x, inv_order, indices.shape)
        return x.squeeze(-2)


def fuse_switch_glu(sw) -> bool:
    """Fuse a SwitchGLU's gate and up in place; False (unchanged) when they do not fuse or the activation is not
    SwiGLU."""
    from mlx_lm.models.switch_layers import SwiGLU

    if type(sw).__name__ != "SwitchGLU" or not isinstance(getattr(sw, "activation", None), SwiGLU):
        return False
    try:
        gu = _concat_switch([sw.gate_proj, sw.up_proj])
    except ValueError:
        return False
    sw.hidden = sw.gate_proj.output_dims
    sw.gate_up_proj = gu
    del sw.gate_proj, sw.up_proj
    sw.__class__ = type("Fused" + type(sw).__name__, (FusedSwitchGLU, type(sw)), {})
    return True


class FusedFlintMoe(nn.Module):
    """Flint's SparseMoeBlock: the router's float32 logits from its bf16 weight in one kernel, the choice (and the
    slots' order for the expert kernels) in another. With ``residual``, returns ``residual`` + the block's output, the
    add inside the last kernel (FusedFlintLayer)."""

    def __call__(self, x: mx.array, residual: Optional[mx.array] = None, norm=None):
        """With ``norm`` (and ``residual``): (residual + the block's output, ``norm`` of it)."""
        sw, D, k = self.switch_mlp, x.shape[-1], self.top_k
        if USE_EXPERT_KERNELS and hasattr(sw, "gate_up_proj") and experts_fit(x, sw.gate_up_proj, sw.down_proj):
            inds, weights, order = route_topk(router(x, self.gate.weight), k, order=True)
            inds2 = inds.reshape(-1, k)
            h = experts_up(x.reshape(-1, D), inds2, sw.gate_up_proj, order)
            out = experts_down(h, inds2, weights.reshape(-1, k), sw.down_proj, self.shared_expert(x).reshape(-1, D), order,
                               residual=None if residual is None else residual.reshape(-1, D), norm=norm)
            if norm is None:
                return out.reshape(x.shape)
            return out[0].reshape(x.shape), out[1].reshape(x.shape)
        inds, weights = route_topk(router(x, self.gate.weight), k)
        y = self.switch_mlp(x, inds)
        y = (y * weights[..., None]).sum(axis=-2).astype(y.dtype)
        y = y + self.shared_expert(x)
        if norm is not None:
            return _add_norm(residual, y, norm)
        return y if residual is None else residual + y


FLINT_ADD_RMS = os.environ.get("LOCALS_FLINT_ADD_RMS", "1") != "0"


def _add_norm(x: mx.array, r: mx.array, norm):
    """(x + r, norm(x + r)): one kernel where norm_kernel.add_rms takes them (the same bits as MLX's add and norm)."""
    from .norm_kernel import add_rms, supported

    if FLINT_ADD_RMS and supported(x.shape[-1]) and x.dtype in (mx.bfloat16, mx.float16) and r.dtype == x.dtype:
        return add_rms(x, r, norm.weight, norm.eps)
    h = x + r
    return h, norm(h)


class FusedFlintLayer(nn.Module):
    """Flint's decoder layer with the attention's residual add in the post-attention norm's kernel (_add_norm), and a
    MoE block whose residual add is the expert combine's (FusedFlintMoe). ``step`` also computes the next layer's
    input norm with the layer's last kernel (FusedFlintBody)."""

    def __call__(self, x: mx.array, mask: Optional[mx.array] = None, cache=None) -> mx.array:
        h, n = _add_norm(x, self.self_attn(self.input_layernorm(x), mask, cache), self.post_attention_layernorm)
        return self.mlp(n, residual=h) if isinstance(self.mlp, FusedFlintMoe) else h + self.mlp(n)

    def step(self, x: mx.array, nx: mx.array, mask, cache, norm):
        """(this layer's output, ``norm`` of it), from its input ``x`` and its input norm ``nx``."""
        h, n = _add_norm(x, self.self_attn(nx, mask, cache), self.post_attention_layernorm)
        if isinstance(self.mlp, FusedFlintMoe):
            return self.mlp(n, residual=h, norm=norm)
        return _add_norm(h, self.mlp(n), norm)


class FusedFlintBody(nn.Module):
    """Flint's layer stack with each layer's input norm computed by the last kernel of the layer before it (the expert
    combine, or the add after a dense MLP): one kernel a layer fewer, the same bits."""

    def __call__(self, inputs: mx.array, cache=None, input_embeddings: Optional[mx.array] = None) -> mx.array:
        from mlx_lm.models.base import create_attention_mask

        h = input_embeddings if input_embeddings is not None else self.embed_tokens(inputs)
        if cache is None:
            cache = [None] * len(self.layers)
        fa_mask = create_attention_mask(h, cache[self.fa_idx])
        swa_mask = create_attention_mask(h, cache[self.swa_idx], window_size=self.args.sliding_window)
        layers = self.layers
        n = layers[0].input_layernorm(h)
        for i, (layer, c) in enumerate(zip(layers, cache)):
            nxt = layers[i + 1].input_layernorm if i + 1 < len(layers) else self.norm
            h, n = layer.step(h, n, swa_mask if layer.use_sliding else fa_mask, c, nxt)
        return n


def fuse_flint_moe(block) -> bool:
    """Flint's SparseMoeBlock (Locals's or mlx-lm's), in place: router, experts and shared expert; False if it is
    another kind of block."""
    from .fuse import _fuse_mlp, _fusable, _swiglu_mlp

    if type(block).__name__ != "SparseMoeBlock" or type(block).__module__.split(".")[-1] != "flint":
        return False
    if getattr(block, "sharding_group", None) is not None or not isinstance(block.gate, nn.Linear) or "bias" in block.gate:
        return False
    if isinstance(block.gate, nn.QuantizedLinear):
        return False
    fuse_switch_glu(block.switch_mlp)
    se = block.shared_expert
    if isinstance(getattr(se, "gate_proj", None), nn.QuantizedLinear) and _fusable([se.gate_proj, se.up_proj]) and _swiglu_mlp(se):
        _fuse_mlp(se)
    block.__class__ = type("Fused" + type(block).__name__, (FusedFlintMoe, type(block)), {})
    return True
