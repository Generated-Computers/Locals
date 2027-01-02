"""Inkling 2's experts read once: NVFP4 and MXFP8 matrices of a visit's experts, applied to every token routed to them.

``slots`` groups a pass's (token, expert) pairs by expert in parallel across a threadgroup (up to ``most`` pairs per
slot). ``xmm`` reads each slot's expert weights once:
- NVFP4 (bf16/fp16, IN % 128 == 0, OUT % 32 == 0): unified kernel dispatching on uniform ``M == 1`` —
  merged 8-row scalar path at M == 1, register-only ``simdgroup_matrix<half, 8, 8>`` MMA for all slots at M >= 2.
- MXFP8 (bf16/fp16, IN % 128 == 0, OUT % 32 == 0): scalar path at M == 1, pure register-only MMA at M >= 2.
- Float32 / unaligned shapes: exact float32 scalar fallback.
"""

import math
from typing import Optional, Tuple

import mlx.core as mx

_HEADER = """
#include <metal_simdgroup_matrix>
using namespace metal;
#define UNROLL _Pragma("clang loop unroll(full)")

#pragma clang fp reassociate(off)
inline float e4m3_(uint8_t b) {  // the scale of 16 weights (MLX's fp8_e4m3; scales are positive)
    const ushort v = min(ushort(b & 127), ushort(126));
    return float(as_type<half>(ushort(v << 7))) * 256.0f;
}
// Exact e4m3 * 2^7 in half via native FP16 subnormal/normal bit layout * 2^15 (zero branches, bit-exact for all v<=126).
inline half e4m3_x128_h_(uint8_t b) {
    const ushort v = min(ushort(b & 127), ushort(126));
    return as_type<half>(ushort(v << 7)) * 32768.0h;
}
// Two NVFP4 weights at once (nibbles i and i + 4), scaled by 2^-14.
inline half2 fp4x2_raw_(uint v) {
    return as_type<half2>(((v & 0x00070007u) << 9) | ((v & 0x00080008u) << 12));
}
inline float2 fp4x2_(uint v) { return float2(fp4x2_raw_(v)); }

// Four signed FP8 E4M3FN bytes -> float4 * 2^-8 (exact for all finite values; E8M0 scale carries * 256.0f).
inline float4 fp8x4_x256inv_(uint u) {
    const ushort4 b = ushort4(as_type<uchar4>(u));
    const ushort4 h = ((b & ushort4(0x80u)) << 8) | ((b & ushort4(0x7fu)) << 7);
    return float4(as_type<half4>(h));
}
inline half4 fp8x4_h_(uint u, half sc_h) {
    const ushort4 b = ushort4(as_type<uchar4>(u));
    return (as_type<half4>(((b & ushort4(0x80u)) << 8) | ((b & ushort4(0x7fu)) << 7)) * 256.0h) * sc_h;
}
inline float e8m0_x256_f_(uint8_t sc) {
    return as_type<float>(uint(sc) << 23) * 256.0f;
}

template <typename T> inline void load8(const device T* p, thread float4& a, thread float4& b);
template <> inline void load8<float>(const device float* p, thread float4& a, thread float4& b) {
    a = *((const device packed_float4*)p); b = *((const device packed_float4*)(p + 4));
}
template <> inline void load8<half>(const device half* p, thread float4& a, thread float4& b) {
    a = float4(*((const device packed_half4*)p)); b = float4(*((const device packed_half4*)(p + 4)));
}
template <> inline void load8<bfloat16_t>(const device bfloat16_t* p, thread float4& a, thread float4& b) {
    const uint4 u = *((const device packed_uint4*)p);
    a = float4(as_type<float>(u.x << 16), as_type<float>(u.x & 0xffff0000u), as_type<float>(u.y << 16), as_type<float>(u.y & 0xffff0000u));
    b = float4(as_type<float>(u.z << 16), as_type<float>(u.z & 0xffff0000u), as_type<float>(u.w << 16), as_type<float>(u.w & 0xffff0000u));
}

template <typename T> inline half4 load_h4(const device T* p);
template <> inline half4 load_h4<float>(const device float* p) { return half4(*((const device packed_float4*)p)); }
template <> inline half4 load_h4<half>(const device half* p) { return *((const device packed_half4*)p); }
template <> inline half4 load_h4<bfloat16_t>(const device bfloat16_t* p) {
    const ushort4 u = ushort4(*((const device packed_ushort4*)p));
    return half4(half(as_type<float>(uint(u.x) << 16)), half(as_type<float>(uint(u.y) << 16)),
                 half(as_type<float>(uint(u.z) << 16)), half(as_type<float>(uint(u.w) << 16)));
}
inline float sigmoid_(float x) { return 1.0f / (1.0f + metal::precise::exp(-x)); }
template <typename T> inline T swiglu_(float gt, float up, float c0, float c1) {
    const float g = float(T(gt)), u = float(T(up));
    return T(metal::precise::tanh(g / c0) * c0 * sigmoid_(g) * metal::precise::tanh(u / c1) * c1);
}
inline void mma_lane_(ushort lane, thread short& fm, thread short& fn) {
    const short qid = lane / 4;
    fm = (qid & 4) + ((lane / 2) % 4);
    fn = (qid & 2) * 2 + (lane % 2) * 2;
}
"""

_MMA_PROBE_SRC = """
    const ushort lane = thread_index_in_simdgroup;
    threadgroup float bf[64];
    threadgroup half bh[64];
    if (lane < 32) {
        bf[lane] = float(lane); bf[lane + 32] = float(lane + 32);
        bh[lane] = half(lane);  bh[lane + 32] = half(lane + 32);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_matrix<float, 8, 8> mf;
    simdgroup_matrix<half, 8, 8> mh;
    simdgroup_load(mf, bf, 8);
    simdgroup_load(mh, bh, 8);
    short fm, fn;
    mma_lane_(lane, fm, fn);
    const auto ef = mf.thread_elements();
    const auto eh = mh.thread_elements();
    out_f[fm * 8 + fn] = ef[0];
    out_f[fm * 8 + fn + 1] = ef[1];
    out_h[fm * 8 + fn] = float(eh[0]);
    out_h[fm * 8 + fn + 1] = float(eh[1]);
"""

_SLOTS_SERIAL_SRC = """
    if (thread_position_in_grid.x != 0) return;
    int count[E], start[E];
    for (int e = 0; e < E; e++) count[e] = 0;
    for (int p = 0; p < P; p++) count[inds[p]]++;
    int s = 0;
    for (int e = 0; e < E; e++) {
        start[e] = s;
        for (int left = count[e]; left > 0; left -= M) { slot_e[s] = e; slot_n[s] = min(left, M); s++; }
        count[e] = 0;
    }
    for (; s < S; s++) { slot_e[s] = -1; slot_n[s] = 0; }
    for (int p = 0; p < P; p++) {
        const int e = int(inds[p]), i = count[e]++;
        slot_p[size_t(start[e] + i / M) * M + i % M] = p;
    }
"""

# Parallel threadgroup slots for E divisible by 32 (e.g., E=128: 4 simdgroups, 1 thread per expert).
# Phase 3 scans inds in ascending pair order per active expert so slot assignment is strictly deterministic.
_SLOTS_PAR_SRC = """
    constexpr int NSG = E / 32;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lid = thread_index_in_simdgroup;
    threadgroup atomic_int count[E];
    threadgroup int sg_tot[NSG];

    atomic_store_explicit(&count[tid], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int p = int(tid); p < P; p += E) {
        atomic_fetch_add_explicit(&count[inds[p]], 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int c = atomic_load_explicit(&count[tid], memory_order_relaxed);
    const int nslots = (c + M - 1) / M;
    const int pfx = simd_prefix_exclusive_sum(nslots);
    if (lid == 31) sg_tot[sg] = pfx + nslots;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int base = 0;
    for (uint g = 0; g < sg; g++) base += sg_tot[g];
    const int st = base + pfx;
    int total_s = 0;
    for (int g = 0; g < NSG; g++) total_s += sg_tot[g];

    for (int k = 0, left = c; left > 0; left -= M, k++) {
        slot_e[st + k] = int(tid);
        slot_n[st + k] = min(left, M);
    }
    for (int s = total_s + int(tid); s < S; s += E) {
        slot_e[s] = -1;
        slot_n[s] = 0;
    }
    if (c > 0) {
        int i = 0;
        for (int p = 0; p < P; p++) {
            if (int(inds[p]) == int(tid)) {
                slot_p[size_t(st + i / M) * M + i % M] = p;
                i++;
            }
        }
    }
"""

# Shared MMA epilogue fragment (expects acc[TN], ep_scale, n0, fm, fn, m, p0, p1, prm, y).
_XMM_MMA_EPILOGUE = """
    const float c0 = prm[0], c1 = prm[1];
    UNROLL for (int t = 0; t < TN; t++) {
        const int row = n0 + t * 8 + fm;
        const auto ev = acc[t].thread_elements();
        const float v0 = ev[0] * ep_scale, v1 = ev[1] * ep_scale;
        if constexpr (ACT) {
            const float u0 = simd_shuffle_xor(v0, 2), u1 = simd_shuffle_xor(v1, 2);
            if ((fm & 1) == 0) {
                if (int(fn) < m) y[size_t(p0) * (OUT / 2) + row / 2] = swiglu_<T>(v0, u0, c0, c1);
                if (int(fn) + 1 < m) y[size_t(p1) * (OUT / 2) + row / 2] = swiglu_<T>(v1, u1, c0, c1);
            }
        } else {
            if (int(fn) < m) y[size_t(p0) * OUT + row] = T(v0);
            if (int(fn) + 1 < m) y[size_t(p1) * OUT + row] = T(v1);
        }
    }
"""

# Exact float32 scalar NVFP4 fallback (used for float32 dtype or small test shapes with IN % 128 != 0).
_XMM_SCALAR_SRC = """
    const uint s = thread_position_in_grid.y;
    const int e = slot_e[s];
    if (e < 0) return;
    const int m = slot_n[s];
    const uint lid = thread_index_in_simdgroup;
    const int row0 = int(threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup) * 4;
    const size_t WROW = IN / 8, GROW = IN / 16;
    const device uint* wp = w + (size_t(e) * OUT + row0) * WROW + lid;
    const device uint8_t* sp = sc + (size_t(e) * OUT + row0) * GROW + lid / 2;
    const device T* xp[M];
    float acc[4][M];
    UNROLL for (int j = 0; j < M; j++) {
        const int p = slot_p[size_t(s) * M + min(j, m - 1)];
        xp[j] = x + size_t(XPAIR ? p : p / K) * IN + lid * 8;
        UNROLL for (int r = 0; r < 4; r++) acc[r][j] = 0.0f;
    }
    for (int k = 0; k + int(lid) * 8 < IN; k += 256) {
        float4 xa[M], xb[M];
        UNROLL for (int j = 0; j < M; j++) load8<T>(xp[j] + k, xa[j], xb[j]);
        UNROLL for (int r = 0; r < 4; r++) {
            const uint pack = wp[size_t(r) * WROW];
            const float scale = e4m3_(sp[size_t(r) * GROW]);
            const float2 w04 = fp4x2_(pack), w15 = fp4x2_(pack >> 4), w26 = fp4x2_(pack >> 8), w37 = fp4x2_(pack >> 12);
            const float4 wa = float4(w04.x, w15.x, w26.x, w37.x), wb = float4(w04.y, w15.y, w26.y, w37.y);
            UNROLL for (int j = 0; j < M; j++) acc[r][j] += scale * (dot(wa, xa[j]) + dot(wb, xb[j]));
        }
        wp += 32;
        sp += 16;
    }
    const float g = gs[e] * (16384.0f / 2688.0f);
    const float c0 = prm[0], c1 = prm[1];
    UNROLL for (int j = 0; j < M; j++) {
        float v[4];
        UNROLL for (int r = 0; r < 4; r++) v[r] = simd_sum(acc[r][j]) * g;
        if (lid != 0 || j >= m) continue;
        const size_t p = size_t(slot_p[size_t(s) * M + j]);
        if constexpr (ACT) {
            UNROLL for (int h = 0; h < 2; h++) y[p * (OUT / 2) + row0 / 2 + h] = swiglu_<T>(v[2 * h], v[2 * h + 1], c0, c1);
        } else {
            UNROLL for (int r = 0; r < 4; r++) y[p * OUT + row0 + r] = T(v[r]);
        }
    }
"""

# Unified NVFP4 kernel: M == 1 uses merged 8-row scalar path (MMA path DCE'd when M == 1);
# M >= 2 always uses register-only simdgroup_matrix<half, 8, 8> MMA (never dispatches on slot_n[s]).
_XMM_HYBRID_NVFP4_SRC = """
    const uint s = thread_position_in_grid.y;
    const int e = slot_e[s];
    if (e < 0) return;
    const ushort lane = thread_index_in_simdgroup;
    const ushort sg = simdgroup_index_in_threadgroup;
    constexpr int WROW = IN / 8;
    constexpr int GROW = IN / 16;
    const int n0 = (int(threadgroup_position_in_grid.x) * NSG + int(sg)) * (8 * TN);
    if (n0 >= OUT) return;

    if (M == 1) {
        const int p0 = slot_p[size_t(s) * M];
        const device T* xp0 = x + size_t(XPAIR ? p0 : p0 / K) * IN + lane * 8;
        const float g = gs[e] * (16384.0f / 2688.0f);
        const float c0 = prm[0], c1 = prm[1];
        UNROLL for (int t = 0; t < TN; t++) {
            const int row0 = n0 + t * 8;
            const device uint* wp = w + (size_t(e) * OUT + row0) * WROW + lane;
            const device uint8_t* sp = sc + (size_t(e) * OUT + row0) * GROW + lane / 2;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int k = 0; k + int(lane) * 8 < IN; k += 256) {
                float4 xa, xb;
                load8<T>(xp0 + k, xa, xb);
                UNROLL for (int r = 0; r < 8; r++) {
                    const uint pack = wp[size_t(r) * WROW];
                    const float scale = e4m3_(sp[size_t(r) * GROW]);
                    const float2 w04 = fp4x2_(pack), w15 = fp4x2_(pack >> 4), w26 = fp4x2_(pack >> 8), w37 = fp4x2_(pack >> 12);
                    const float4 wa = float4(w04.x, w15.x, w26.x, w37.x), wb = float4(w04.y, w15.y, w26.y, w37.y);
                    acc[r] = fma(scale, dot(wa, xa) + dot(wb, xb), acc[r]);
                }
                wp += 32;
                sp += 16;
            }
            float v[8];
            UNROLL for (int r = 0; r < 8; r++) v[r] = simd_sum(acc[r]) * g;
            if (lane == 0) {
                if constexpr (ACT) {
                    UNROLL for (int h = 0; h < 4; h++) y[size_t(p0) * (OUT / 2) + row0 / 2 + h] = swiglu_<T>(v[2 * h], v[2 * h + 1], c0, c1);
                } else {
                    UNROLL for (int r = 0; r < 8; r++) y[size_t(p0) * OUT + row0 + r] = T(v[r]);
                }
            }
        }
        return;
    }

    const int m = slot_n[s];
    short fm, fn;
    mma_lane_(lane, fm, fn);
    const short c = fn / 2;

    simdgroup_matrix<float, 8, 8> acc[TN];
    UNROLL for (int t = 0; t < TN; t++) acc[t] = simdgroup_matrix<float, 8, 8>(0);

    const device uint* wp[TN];
    const device uint8_t* sp[TN];
    UNROLL for (int t = 0; t < TN; t++) {
        const int row = n0 + t * 8 + fm;
        wp[t] = w + (size_t(e) * OUT + row) * WROW + c * 4;
        sp[t] = sc + (size_t(e) * OUT + row) * GROW + c * 2;
    }

    const int xoff = 32 * (fm / 2) + 4 * (fm % 2);
    const int p0 = slot_p[size_t(s) * M + min(int(fn), m - 1)];
    const int p1 = slot_p[size_t(s) * M + min(int(fn) + 1, m - 1)];
    const device T* xr0 = x + size_t(XPAIR ? p0 : p0 / K) * IN + xoff;
    const device T* xr1 = x + size_t(XPAIR ? p1 : p1 / K) * IN + xoff;

    uint4 wv[TN];
    UNROLL for (int t = 0; t < TN; t++) wv[t] = *((const device packed_uint4*)wp[t]);

    for (int k = 0; k < IN; k += 128) {
        simdgroup_matrix<half, 8, 8> bf[16];
        UNROLL for (int q = 0; q < 4; q++) {
            const half4 h0 = load_h4<T>(xr0 + k + q * 8);
            const half4 h1 = load_h4<T>(xr1 + k + q * 8);
            bf[q * 4 + 0].thread_elements()[0] = h0.x; bf[q * 4 + 0].thread_elements()[1] = h1.x;
            bf[q * 4 + 1].thread_elements()[0] = h0.y; bf[q * 4 + 1].thread_elements()[1] = h1.y;
            bf[q * 4 + 2].thread_elements()[0] = h0.z; bf[q * 4 + 2].thread_elements()[1] = h1.z;
            bf[q * 4 + 3].thread_elements()[0] = h0.w; bf[q * 4 + 3].thread_elements()[1] = h1.w;
        }
        UNROLL for (int t = 0; t < TN; t++) {
            const uint4 cur = wv[t];
            if (k + 128 < IN) wv[t] = *((const device packed_uint4*)(wp[t] + (k + 128) / 8));
            const half2 s0 = half2(e4m3_x128_h_(sp[t][k / 16]));
            const half2 s1 = half2(e4m3_x128_h_(sp[t][k / 16 + 1]));
            UNROLL for (int q = 0; q < 4; q++) {
                const uint word = cur[q];
                const half2 sc_h = (q < 2) ? s0 : s1;
                UNROLL for (int p = 0; p < 4; p++) {
                    const half2 wpair = fp4x2_raw_(word >> (4 * p)) * sc_h;
                    simdgroup_matrix<half, 8, 8> a;
                    a.thread_elements()[0] = wpair.x;
                    a.thread_elements()[1] = wpair.y;
                    simdgroup_multiply_accumulate(acc[t], a, bf[q * 4 + p], acc[t]);
                }
            }
        }
    }

    const float ep_scale = gs[e] * (128.0f / 2688.0f);
""" + _XMM_MMA_EPILOGUE

# MXFP8 read-once scalar kernel (M=1 or float32/unaligned/wide-scale fallback; unified over M <= 8).
_XMM_SCALAR_MXFP8_SRC = """
    const uint s = thread_position_in_grid.y;
    const int e = slot_e[s];
    if (e < 0) return;
    const int m = slot_n[s];
    const ushort lane = thread_index_in_simdgroup;
    const ushort sg = simdgroup_index_in_threadgroup;
    constexpr int WROW = IN / 4;
    constexpr int GROW = IN / 32;
    const int n0 = (int(threadgroup_position_in_grid.x) * NSG + int(sg)) * (8 * TN);
    if (n0 >= OUT) return;

    const device T* xp[M];
    UNROLL for (int j = 0; j < M; j++) {
        const int p = slot_p[size_t(s) * M + min(j, m - 1)];
        xp[j] = x + size_t(XPAIR ? p : p / K) * IN + lane * 8;
    }
    const float c0 = prm[0], c1 = prm[1];
    UNROLL for (int blk = 0; blk < 2 * TN; blk++) {
        const int row0 = n0 + blk * 4;
        const device uint* wp = w + (size_t(e) * OUT + row0) * WROW + lane * 2;
        const device uint8_t* sp = sc + (size_t(e) * OUT + row0) * GROW + lane / 4;
        float acc[M][4];
        UNROLL for (int j = 0; j < M; j++) {
            UNROLL for (int r = 0; r < 4; r++) acc[j][r] = 0.0f;
        }
        for (int k = 0; k + int(lane) * 8 < IN; k += 256) {
            float4 xa[M], xb[M];
            UNROLL for (int j = 0; j < M; j++) load8<T>(xp[j] + k, xa[j], xb[j]);
            UNROLL for (int r = 0; r < 4; r++) {
                const uint2 u = *((const device packed_uint2*)(wp + size_t(r) * WROW));
                const float scale = e8m0_x256_f_(sp[size_t(r) * GROW]);
                const float4 wa = fp8x4_x256inv_(u.x);
                const float4 wb = fp8x4_x256inv_(u.y);
                UNROLL for (int j = 0; j < M; j++) acc[j][r] = fma(scale, dot(wa, xa[j]) + dot(wb, xb[j]), acc[j][r]);
            }
            wp += 64;
            sp += 8;
        }
        UNROLL for (int j = 0; j < M; j++) {
            float v[4];
            UNROLL for (int r = 0; r < 4; r++) v[r] = simd_sum(acc[j][r]);
            if (lane != 0 || j >= m) continue;
            const size_t p = size_t(slot_p[size_t(s) * M + j]);
            if constexpr (ACT) {
                UNROLL for (int h = 0; h < 2; h++) y[p * (OUT / 2) + row0 / 2 + h] = swiglu_<T>(v[2 * h], v[2 * h + 1], c0, c1);
            } else {
                UNROLL for (int r = 0; r < 4; r++) y[p * OUT + row0 + r] = T(v[r]);
            }
        }
    }
"""

# Pure MMA MXFP8 read-once kernel for M >= 2 (2x packed_uint4 loads, register-only MMA).
_XMM_MMA_MXFP8_SRC = """
    const uint s = thread_position_in_grid.y;
    const int e = slot_e[s];
    if (e < 0) return;
    const int m = slot_n[s];
    const ushort lane = thread_index_in_simdgroup;
    const ushort sg = simdgroup_index_in_threadgroup;
    constexpr int WROW = IN / 4;
    constexpr int GROW = IN / 32;
    const int n0 = (int(threadgroup_position_in_grid.x) * NSG + int(sg)) * (8 * TN);
    if (n0 >= OUT) return;

    short fm, fn;
    mma_lane_(lane, fm, fn);
    const short c = fn / 2;

    simdgroup_matrix<float, 8, 8> acc[TN];
    UNROLL for (int t = 0; t < TN; t++) acc[t] = simdgroup_matrix<float, 8, 8>(0);

    const device uint* wp[TN];
    const device uint8_t* sp[TN];
    UNROLL for (int t = 0; t < TN; t++) {
        const int row = n0 + t * 8 + fm;
        wp[t] = w + (size_t(e) * OUT + row) * WROW + c * 8;
        sp[t] = sc + (size_t(e) * OUT + row) * GROW + c;
    }

    const int xoff = 32 * (fm / 2) + 16 * (fm % 2);
    const int p0 = slot_p[size_t(s) * M + min(int(fn), m - 1)];
    const int p1 = slot_p[size_t(s) * M + min(int(fn) + 1, m - 1)];
    const device T* xr0 = x + size_t(XPAIR ? p0 : p0 / K) * IN + xoff;
    const device T* xr1 = x + size_t(XPAIR ? p1 : p1 / K) * IN + xoff;

    uint4 lo_pf[TN], hi_pf[TN];
    UNROLL for (int t = 0; t < TN; t++) {
        lo_pf[t] = *((const device packed_uint4*)wp[t]);
        hi_pf[t] = *((const device packed_uint4*)(wp[t] + 4));
    }

    const int exp_off = int(prm[2]);
    for (int k = 0; k < IN; k += 128) {
        simdgroup_matrix<half, 8, 8> bf[16];
        UNROLL for (int q = 0; q < 4; q++) {
            const half4 h0 = load_h4<T>(xr0 + k + q * 4);
            const half4 h1 = load_h4<T>(xr1 + k + q * 4);
            bf[q * 4 + 0].thread_elements()[0] = h0.x; bf[q * 4 + 0].thread_elements()[1] = h1.x;
            bf[q * 4 + 1].thread_elements()[0] = h0.y; bf[q * 4 + 1].thread_elements()[1] = h1.y;
            bf[q * 4 + 2].thread_elements()[0] = h0.z; bf[q * 4 + 2].thread_elements()[1] = h1.z;
            bf[q * 4 + 3].thread_elements()[0] = h0.w; bf[q * 4 + 3].thread_elements()[1] = h1.w;
        }
        UNROLL for (int t = 0; t < TN; t++) {
            const uint4 lo = lo_pf[t], hi = hi_pf[t];
            if (k + 128 < IN) {
                lo_pf[t] = *((const device packed_uint4*)(wp[t] + (k + 128) / 4));
                hi_pf[t] = *((const device packed_uint4*)(wp[t] + (k + 128) / 4 + 4));
            }
            const uint8_t sc_raw = sp[t][k / 32];
            const int sc_adj = int(sc_raw) - exp_off;
            const half sc_h = (sc_raw != 0 && sc_adj >= 99) ? half(as_type<float>(uint(sc_adj + 4) << 23)) : 0.0h;
            UNROLL for (int q = 0; q < 4; q++) {
                const half4 w0 = fp8x4_h_(lo[q], sc_h);
                const half4 w1 = fp8x4_h_(hi[q], sc_h);
                UNROLL for (int b = 0; b < 4; b++) {
                    simdgroup_matrix<half, 8, 8> a;
                    a.thread_elements()[0] = w0[b];
                    a.thread_elements()[1] = w1[b];
                    simdgroup_multiply_accumulate(acc[t], a, bf[q * 4 + b], acc[t]);
                }
            }
        }
    }

    const float ep_scale = prm[3];
""" + _XMM_MMA_EPILOGUE

_kernels: dict = {}
_prm_cache: dict = {}
_MMA_LAYOUT_OK: Optional[bool] = None


def _kernel(name, inputs, outputs, source):
    if name not in _kernels:
        _kernels[name] = mx.fast.metal_kernel(name="locals_inkling_" + name, input_names=inputs, output_names=outputs,
                                              source=source, header=_HEADER)
    return _kernels[name]


def _prm(caps: Optional[Tuple[float, float]], exp_offset: int = 0) -> mx.array:
    c0, c1 = caps or (1.0, 1.0)
    key = (c0, c1, exp_offset)
    arr = _prm_cache.get(key)
    if arr is None:
        arr = _prm_cache[key] = mx.array((c0, c1, float(exp_offset), math.ldexp(0.0625, exp_offset)), dtype=mx.float32)
    return arr


def validate_mxfp8_scale_array(scales: mx.array) -> Tuple[int, bool]:
    """Validate an MXFP8 E8M0 ``uint8`` scale tensor and return ``(exp_offset, mma_safe)``.

    Rejects invalid E8M0 NaN (255). Computes a uniform ``exp_offset`` (positive to shift
    exponents > 130 down, negative to shift small non-zero exponents < 99 up) when the
    non-zero dynamic range fits FP16 MMA (``99 <= sc - exp_offset <= 130``); otherwise
    directs ``xmm`` to the FP32 scalar path.
    """
    if scales.dtype != mx.uint8:
        raise ValueError(f"MXFP8 scales must be uint8 E8M0 (got {scales.dtype})")
    if scales.size == 0:
        return 0, True
    sc_max = int(mx.max(scales).item())
    if sc_max >= 255:
        raise ValueError(f"MXFP8 scales contain invalid E8M0 NaN exponent {sc_max} (valid range 0..254)")
    if sc_max == 0:
        return 0, True
    sc_nz_min = int(mx.min(mx.where(scales > 0, scales, mx.array(254, dtype=mx.uint8))).item())
    if sc_max > 130:
        exp_offset = sc_max - 130
        mma_safe = (sc_max <= 250) and (sc_nz_min - exp_offset >= 99)
        return exp_offset, mma_safe
    if sc_nz_min >= 99:
        return 0, True
    shift = min(130 - sc_max, 122)
    exp_offset = -shift
    mma_safe = (sc_nz_min + shift >= 99)
    return exp_offset, mma_safe


def validate_mxfp8_scales(lin) -> Tuple[int, bool]:
    """Validate and cache ``(exp_offset, mma_safe)`` on an MXFP8 ``SwitchLinear`` keyed on ``lin.scales`` identity."""
    scales = lin.scales
    cached = getattr(lin, "_ink_mxfp8_scales", None)
    if cached is not None and cached[0] is scales:
        return cached[1], cached[2]
    res = validate_mxfp8_scale_array(scales)
    object.__setattr__(lin, "_ink_mxfp8_scales", (scales, res[0], res[1]))
    return res


def mma_layout_ok() -> bool:
    """One-time runtime probe verifying this Metal GPU's simdgroup_matrix<float/half, 8, 8> thread_elements() lane map."""
    global _MMA_LAYOUT_OK
    if _MMA_LAYOUT_OK is None:
        if not mx.metal.is_available():
            _MMA_LAYOUT_OK = False
        else:
            out_f, out_h = _kernel("mma_probe", ["dummy"], ["out_f", "out_h"], _MMA_PROBE_SRC)(
                inputs=[mx.zeros((1,), dtype=mx.float32)], grid=(32, 1, 1), threadgroup=(32, 1, 1),
                output_shapes=[(64,), (64,)], output_dtypes=[mx.float32, mx.float32])
            mx.eval(out_f, out_h)
            want = [float(i) for i in range(64)]
            _MMA_LAYOUT_OK = out_f.tolist() == want and out_h.tolist() == want
    return _MMA_LAYOUT_OK


def slots(inds: mx.array, experts: int, most: int):
    """The pairs of ``inds`` (tokens, k), a token's experts, grouped by expert: of each slot its expert (-1: unused),
    how many pairs it has (at most ``most``) and which. An expert with more has several slots."""
    P = inds.size
    S = min(P, min(experts, P) + P // most)
    if experts >= 32 and experts <= 256 and experts % 32 == 0:
        return _kernel("slots_par", ["inds"], ["slot_e", "slot_n", "slot_p"], _SLOTS_PAR_SRC)(
            inputs=[inds], template=[("E", experts), ("P", P), ("S", S), ("M", most)],
            grid=(experts, 1, 1), threadgroup=(experts, 1, 1),
            output_shapes=[(S,), (S,), (S, most)], output_dtypes=[mx.int32, mx.int32, mx.int32])
    return _kernel("slots", ["inds"], ["slot_e", "slot_n", "slot_p"], _SLOTS_SERIAL_SRC)(
        inputs=[inds], template=[("E", experts), ("P", P), ("S", S), ("M", most)],
        grid=(1, 1, 1), threadgroup=(1, 1, 1),
        output_shapes=[(S,), (S,), (S, most)], output_dtypes=[mx.int32, mx.int32, mx.int32])


def can_mma(experts, dtype, M: int) -> bool:
    """Whether both gate_up_proj and down_proj satisfy the MMA alignment/dtype/GPU contract for M >= 2."""
    if dtype == mx.float32 or M < 2 or not mma_layout_ok():
        return False
    for lin in (experts.gate_up_proj, experts.down_proj):
        mode = getattr(lin, "mode", "nvfp4")
        in_mul = 4 if mode == "mxfp8" else 8
        if (lin.weight.shape[2] * in_mul) % 128 != 0 or lin.weight.shape[1] % 32 != 0:
            return False
        if mode == "mxfp8" and not validate_mxfp8_scales(lin)[1]:
            return False
    return True


def xmm(lin, x: mx.array, table, pairs: int, k: int, per_pair: bool, caps: Optional[Tuple[float, float]] = None) -> mx.array:
    """``lin`` (a quantized SwitchLinear in NVFP4 or MXFP8) of the slots' pairs: (pairs, out), or with
    ``caps`` the softcapped SwiGLU of its interleaved gate and up rows, (pairs, out / 2)."""
    slot_e, slot_n, slot_p = table
    _, OUT, wrow = lin.weight.shape
    M = slot_p.shape[1]
    act = caps is not None
    out_shape = [(pairs, OUT // 2 if act else OUT)]
    mma_in_align, mma_out_align = 128, 32

    match getattr(lin, "mode", "nvfp4"):
        case "mxfp8":
            IN = wrow * 4
            exp_offset, mma_safe = validate_mxfp8_scales(lin)
            prm = _prm(caps, exp_offset)
            use_mma = (x.dtype != mx.float32 and M >= 2 and mma_safe and IN % mma_in_align == 0
                       and OUT % mma_out_align == 0 and mma_layout_ok())
            assert M <= 8 or use_mma, (
                f"MXFP8 xmm with M={M} requires MMA-aligned dims and FP16-compatible scale range "
                f"(IN={IN}, OUT={OUT}, dtype={x.dtype}, mma_safe={mma_safe})"
            )
            if use_mma:
                nsg, tn = 4, 1
                n_tg = (OUT + 8 * tn * nsg - 1) // (8 * tn * nsg)
                return _kernel("xmm_mma_mxfp8", ["w", "sc", "x", "slot_e", "slot_n", "slot_p", "prm"], ["y"], _XMM_MMA_MXFP8_SRC)(
                    inputs=[lin.weight, lin.scales, x, slot_e, slot_n, slot_p, prm],
                    template=[("T", x.dtype), ("IN", IN), ("OUT", OUT), ("M", M), ("K", k),
                              ("XPAIR", per_pair), ("ACT", act), ("NSG", nsg), ("TN", tn)],
                    grid=(n_tg * nsg * 32, slot_e.shape[0], 1), threadgroup=(nsg * 32, 1, 1),
                    output_shapes=out_shape, output_dtypes=[x.dtype])[0]
            nsg, tn = 2, (2 if (M == 1 and OUT % mma_out_align == 0) else 1)
            n_tg = (OUT + 8 * tn * nsg - 1) // (8 * tn * nsg)
            return _kernel("xmm_sc_mxfp8", ["w", "sc", "x", "slot_e", "slot_n", "slot_p", "prm"], ["y"], _XMM_SCALAR_MXFP8_SRC)(
                inputs=[lin.weight, lin.scales, x, slot_e, slot_n, slot_p, prm],
                template=[("T", x.dtype), ("IN", IN), ("OUT", OUT), ("M", M), ("K", k),
                          ("XPAIR", per_pair), ("ACT", act), ("NSG", nsg), ("TN", tn)],
                grid=(n_tg * nsg * 32, slot_e.shape[0], 1), threadgroup=(nsg * 32, 1, 1),
                output_shapes=out_shape, output_dtypes=[x.dtype])[0]
        case _:
            IN = wrow * 8
            prm = _prm(caps)

    if x.dtype != mx.float32 and IN % mma_in_align == 0 and OUT % mma_out_align == 0 and (M == 1 or mma_layout_ok()):
        nsg, tn = 4, 1
        n_tg = (OUT + 8 * tn * nsg - 1) // (8 * tn * nsg)
        return _kernel("xmm_hyb_nvfp4", ["w", "sc", "gs", "x", "slot_e", "slot_n", "slot_p", "prm"], ["y"], _XMM_HYBRID_NVFP4_SRC)(
            inputs=[lin.weight, lin.scales, lin.global_scale, x, slot_e, slot_n, slot_p, prm],
            template=[("T", x.dtype), ("IN", IN), ("OUT", OUT), ("M", M), ("K", k),
                      ("XPAIR", per_pair), ("ACT", act), ("NSG", nsg), ("TN", tn)],
            grid=(n_tg * nsg * 32, slot_e.shape[0], 1), threadgroup=(nsg * 32, 1, 1),
            output_shapes=out_shape, output_dtypes=[x.dtype])[0]

    assert OUT % 8 == 0 and wrow % 2 == 0, f"NVFP4 scalar xmm requires OUT%8==0 and wrow%2==0 (OUT={OUT}, wrow={wrow})"
    return _kernel("xmm", ["w", "sc", "gs", "x", "slot_e", "slot_n", "slot_p", "prm"], ["y"], _XMM_SCALAR_SRC)(
        inputs=[lin.weight, lin.scales, lin.global_scale, x, slot_e, slot_n, slot_p, prm],
        template=[("T", x.dtype), ("IN", IN), ("OUT", OUT), ("M", M), ("K", k), ("XPAIR", per_pair), ("ACT", act)],
        grid=(OUT // 8 * 64, slot_e.shape[0], 1), threadgroup=(64, 1, 1),
        output_shapes=out_shape, output_dtypes=[x.dtype])[0]
