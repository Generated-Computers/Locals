"""Inkling 2's experts read once: NVFP4 and MXFP8 matrices of a visit's experts, applied to every token routed to them.

``slots`` groups a pass's (token, expert) pairs by expert in parallel across a threadgroup (up to ``most`` pairs per
slot). ``xmm`` reads each slot's expert weights once:
- At M<=2 (NVFP4 and MXFP8): 32-lane scalar dot path.
- At M>=3 (NVFP4 and MXFP8, bf16/fp16, IN % 128 == 0): hybrid dispatch per slot on uniform ``slot_n[s]`` — fast scalar
  path for 1-2 tokens, register-only ``simdgroup_matrix<half, 8, 8>`` MMA for 3-8 tokens (with ``most=8`` eliminating
  duplicate expert reads).
"""

from typing import Optional, Tuple

import mlx.core as mx

_HEADER = """
#include <metal_simdgroup_matrix>
using namespace metal;
#define UNROLL _Pragma("clang loop unroll(full)")

inline float e4m3_(uint8_t b) {  // the scale of 16 weights (MLX's fp8_e4m3; scales are positive)
    const ushort v = min(ushort(b & 127), ushort(126));
    return float(as_type<half>(ushort((v << 7) | (((v + 1) >> 7) << 14)))) * 256.0f;
}
// Exact e4m3 * 2^7 directly in half exponent bits (no multiply to reassociate, zero subnormals for e4 >= 1).
inline half e4m3_x128_h_(uint8_t b) {
    const ushort v = min(ushort(b & 127), ushort(126));
    const ushort e4 = v >> 3;
    return e4 == 0 ? half(v) * 0.25h : as_type<half>(ushort((v << 7) + (15 << 10)));
}
// Two NVFP4 weights at once (nibbles i and i + 4), scaled by 2^-14.
inline half2 fp4x2_raw_(uint v) {
    return as_type<half2>(((v & 0x00070007u) << 9) | ((v & 0x00080008u) << 12));
}
inline float2 fp4x2_(uint v) { return float2(fp4x2_raw_(v)); }

// Signed FP8 E4M3FN byte -> half * 2^-8 (exact for all finite values; E8M0 scale carries * 256.0f).
inline half fp8_e4m3_x256inv_h_(uint8_t b) {
    const ushort s = ushort(b & 0x80u) << 8;
    const ushort v = ushort(b & 0x7fu);
    return as_type<half>(ushort(s | (v << 7)));
}
inline half fp8_e4m3_h_(uint8_t b) {
    const ushort s = ushort(b & 0x80u) << 8;
    const ushort v = ushort(b & 0x7fu);
    const ushort e4 = v >> 3;
    if (e4 == 0) {
        const half mag = half(v) * half(1.0f / 512.0f);
        return s ? -mag : mag;
    }
    return as_type<half>(ushort(s | ((v << 7) + (8 << 10))));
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
    const uint2 u = *((const device packed_uint2*)p);
    return half4(
        half(as_type<float>(u.x << 16)),
        half(as_type<float>(u.x & 0xffff0000u)),
        half(as_type<float>(u.y << 16)),
        half(as_type<float>(u.y & 0xffff0000u))
    );
}
inline float sigmoid_(float x) { return 1.0f / (1.0f + metal::precise::exp(-x)); }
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
_SLOTS_PAR_SRC = """
    constexpr int NSG = E / 32;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lid = thread_index_in_simdgroup;
    threadgroup atomic_int count[E];
    threadgroup int start[E];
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
    start[tid] = st;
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
    atomic_store_explicit(&count[tid], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int p = int(tid); p < P; p += E) {
        const int e = int(inds[p]);
        const int i = atomic_fetch_add_explicit(&count[e], 1, memory_order_relaxed);
        slot_p[size_t(start[e] + i / M) * M + i % M] = p;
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
    UNROLL for (int j = 0; j < M; j++) {
        float v[4];
        UNROLL for (int r = 0; r < 4; r++) v[r] = simd_sum(acc[r][j]) * g;
        if (lid != 0 || j >= m) continue;
        const size_t p = size_t(slot_p[size_t(s) * M + j]);
        if (ACT) {
            UNROLL for (int h = 0; h < 2; h++) {
                const float gt = float(T(v[2 * h])), up = float(T(v[2 * h + 1]));
                y[p * (OUT / 2) + row0 / 2 + h] =
                    T(metal::precise::tanh(gt / prm[0]) * prm[0] * sigmoid_(gt) * metal::precise::tanh(up / prm[1]) * prm[1]);
            }
        } else {
            UNROLL for (int r = 0; r < 4; r++) y[p * OUT + row0 + r] = T(v[r]);
        }
    }
"""

# Hybrid NVFP4 kernel for M >= 2: uniform branch on m = slot_n[s].
# m == 1 uses merged 8-row scalar path (loads x once); m >= 2 uses register-only simdgroup_matrix<half, 8, 8> MMA.
_XMM_HYBRID_NVFP4_SRC = """
    const uint s = thread_position_in_grid.y;
    const int e = slot_e[s];
    if (e < 0) return;
    const int m = slot_n[s];
    const ushort lane = thread_index_in_simdgroup;
    const ushort sg = simdgroup_index_in_threadgroup;
    constexpr int WROW = IN / 8;
    constexpr int GROW = IN / 16;
    const int n0 = (int(threadgroup_position_in_grid.x) * NSG + int(sg)) * (8 * TN);
    if (n0 >= OUT) return;

    if (m == 1) {
        const int p0 = slot_p[size_t(s) * M];
        const device T* xp0 = x + size_t(XPAIR ? p0 : p0 / K) * IN + lane * 8;
        const float g = gs[e] * (16384.0f / 2688.0f);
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
                if (ACT) {
                    UNROLL for (int h = 0; h < 4; h++) {
                        const float gt = float(T(v[2 * h])), up = float(T(v[2 * h + 1]));
                        y[size_t(p0) * (OUT / 2) + row0 / 2 + h] =
                            T(metal::precise::tanh(gt / prm[0]) * prm[0] * sigmoid_(gt) * metal::precise::tanh(up / prm[1]) * prm[1]);
                    }
                } else {
                    UNROLL for (int r = 0; r < 8; r++) y[size_t(p0) * OUT + row0 + r] = T(v[r]);
                }
            }
        }
        return;
    }

    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;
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
    UNROLL for (int t = 0; t < TN; t++) wv[t] = *((const device uint4*)wp[t]);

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
            if (k + 128 < IN) wv[t] = *((const device uint4*)(wp[t] + (k + 128) / 8));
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

    const float g = gs[e] * (128.0f / 2688.0f);
    UNROLL for (int t = 0; t < TN; t++) {
        const int row = n0 + t * 8 + fm;
        const auto ev = acc[t].thread_elements();
        const float v0 = ev[0] * g, v1 = ev[1] * g;
        if (ACT) {
            const float u0 = simd_shuffle_xor(v0, 2), u1 = simd_shuffle_xor(v1, 2);
            if ((fm & 1) == 0) {
                if (int(fn) < m) {
                    const float gt = float(T(v0)), up = float(T(u0));
                    y[size_t(p0) * (OUT / 2) + row / 2] =
                        T(metal::precise::tanh(gt / prm[0]) * prm[0] * sigmoid_(gt) * metal::precise::tanh(up / prm[1]) * prm[1]);
                }
                if (int(fn) + 1 < m) {
                    const float gt = float(T(v1)), up = float(T(u1));
                    y[size_t(p1) * (OUT / 2) + row / 2] =
                        T(metal::precise::tanh(gt / prm[0]) * prm[0] * sigmoid_(gt) * metal::precise::tanh(up / prm[1]) * prm[1]);
                }
            }
        } else {
            if (int(fn) < m) y[size_t(p0) * OUT + row] = T(v0);
            if (int(fn) + 1 < m) y[size_t(p1) * OUT + row] = T(v1);
        }
    }
"""

# MXFP8 read-once scalar kernel (M=1 or float32/unaligned test shapes).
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

    const int p0 = slot_p[size_t(s) * M + 0];
    const int p1 = slot_p[size_t(s) * M + (m > 1 ? 1 : 0)];
    const device T* xp0 = x + size_t(XPAIR ? p0 : p0 / K) * IN + lane * 8;
    const device T* xp1 = x + size_t(XPAIR ? p1 : p1 / K) * IN + lane * 8;
    if (m == 1) {
        UNROLL for (int blk = 0; blk < 2 * TN; blk++) {
            const int row0 = n0 + blk * 4;
            const device uint* wp = w + (size_t(e) * OUT + row0) * WROW + lane * 2;
            const device uint8_t* sp = sc + (size_t(e) * OUT + row0) * GROW + lane / 4;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int k = 0; k + int(lane) * 8 < IN; k += 256) {
                float4 xa, xb;
                load8<T>(xp0 + k, xa, xb);
                UNROLL for (int r = 0; r < 4; r++) {
                    const uint2 u = *((const device uint2*)(wp + size_t(r) * WROW));
                    const float scale = e8m0_x256_f_(sp[size_t(r) * GROW]);
                    const float4 wa = float4(
                        float(fp8_e4m3_x256inv_h_(uint8_t(u.x))),
                        float(fp8_e4m3_x256inv_h_(uint8_t(u.x >> 8))),
                        float(fp8_e4m3_x256inv_h_(uint8_t(u.x >> 16))),
                        float(fp8_e4m3_x256inv_h_(uint8_t(u.x >> 24)))
                    );
                    const float4 wb = float4(
                        float(fp8_e4m3_x256inv_h_(uint8_t(u.y))),
                        float(fp8_e4m3_x256inv_h_(uint8_t(u.y >> 8))),
                        float(fp8_e4m3_x256inv_h_(uint8_t(u.y >> 16))),
                        float(fp8_e4m3_x256inv_h_(uint8_t(u.y >> 24)))
                    );
                    acc[r] = fma(scale, dot(wa, xa) + dot(wb, xb), acc[r]);
                }
                wp += 64;
                sp += 8;
            }
            float v[4];
            UNROLL for (int r = 0; r < 4; r++) v[r] = simd_sum(acc[r]);
            if (lane == 0) {
                if (ACT) {
                    UNROLL for (int h = 0; h < 2; h++) {
                        const float gt = float(T(v[2 * h])), up = float(T(v[2 * h + 1]));
                        y[size_t(p0) * (OUT / 2) + row0 / 2 + h] =
                            T(metal::precise::tanh(gt / prm[0]) * prm[0] * sigmoid_(gt) * metal::precise::tanh(up / prm[1]) * prm[1]);
                    }
                } else {
                    UNROLL for (int r = 0; r < 4; r++) y[size_t(p0) * OUT + row0 + r] = T(v[r]);
                }
            }
        }
    } else {
        UNROLL for (int blk = 0; blk < 2 * TN; blk++) {
            const int row0 = n0 + blk * 4;
            const device uint* wp = w + (size_t(e) * OUT + row0) * WROW + lane * 2;
            const device uint8_t* sp = sc + (size_t(e) * OUT + row0) * GROW + lane / 4;
            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int k = 0; k + int(lane) * 8 < IN; k += 256) {
                float4 xa0, xb0, xa1, xb1;
                load8<T>(xp0 + k, xa0, xb0);
                load8<T>(xp1 + k, xa1, xb1);
                UNROLL for (int r = 0; r < 4; r++) {
                    const uint2 u = *((const device uint2*)(wp + size_t(r) * WROW));
                    const float scale = e8m0_x256_f_(sp[size_t(r) * GROW]);
                    const float4 wa = float4(
                        float(fp8_e4m3_x256inv_h_(uint8_t(u.x))),
                        float(fp8_e4m3_x256inv_h_(uint8_t(u.x >> 8))),
                        float(fp8_e4m3_x256inv_h_(uint8_t(u.x >> 16))),
                        float(fp8_e4m3_x256inv_h_(uint8_t(u.x >> 24)))
                    );
                    const float4 wb = float4(
                        float(fp8_e4m3_x256inv_h_(uint8_t(u.y))),
                        float(fp8_e4m3_x256inv_h_(uint8_t(u.y >> 8))),
                        float(fp8_e4m3_x256inv_h_(uint8_t(u.y >> 16))),
                        float(fp8_e4m3_x256inv_h_(uint8_t(u.y >> 24)))
                    );
                    acc0[r] = fma(scale, dot(wa, xa0) + dot(wb, xb0), acc0[r]);
                    acc1[r] = fma(scale, dot(wa, xa1) + dot(wb, xb1), acc1[r]);
                }
                wp += 64;
                sp += 8;
            }
            float v0[4], v1[4];
            UNROLL for (int r = 0; r < 4; r++) { v0[r] = simd_sum(acc0[r]); v1[r] = simd_sum(acc1[r]); }
            if (lane == 0) {
                if (ACT) {
                    UNROLL for (int h = 0; h < 2; h++) {
                        const float gt0 = float(T(v0[2 * h])), up0 = float(T(v0[2 * h + 1]));
                        y[size_t(p0) * (OUT / 2) + row0 / 2 + h] =
                            T(metal::precise::tanh(gt0 / prm[0]) * prm[0] * sigmoid_(gt0) * metal::precise::tanh(up0 / prm[1]) * prm[1]);
                        const float gt1 = float(T(v1[2 * h])), up1 = float(T(v1[2 * h + 1]));
                        y[size_t(p1) * (OUT / 2) + row0 / 2 + h] =
                            T(metal::precise::tanh(gt1 / prm[0]) * prm[0] * sigmoid_(gt1) * metal::precise::tanh(up1 / prm[1]) * prm[1]);
                    }
                } else {
                    UNROLL for (int r = 0; r < 4; r++) {
                        y[size_t(p0) * OUT + row0 + r] = T(v0[r]);
                        y[size_t(p1) * OUT + row0 + r] = T(v1[r]);
                    }
                }
            }
        }
    }
"""

# Pure MMA MXFP8 read-once kernel for M >= 2 (zero scalar branch bloat; 2x uint4 loads, -36% at M=8).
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

    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;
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
            const uint4 lo = *((const device uint4*)(wp[t] + k / 4));
            const uint4 hi = *((const device uint4*)(wp[t] + k / 4 + 4));
            const half sc_h = half(as_type<float>(uint(min(int(sp[t][k / 32]), 130) + 4) << 23));
            UNROLL for (int q = 0; q < 4; q++) {
                const uint u0 = lo[q], u1 = hi[q];
                UNROLL for (int b = 0; b < 4; b++) {
                    simdgroup_matrix<half, 8, 8> a;
                    a.thread_elements()[0] = fp8_e4m3_h_(uint8_t(u0 >> (8 * b))) * sc_h;
                    a.thread_elements()[1] = fp8_e4m3_h_(uint8_t(u1 >> (8 * b))) * sc_h;
                    simdgroup_multiply_accumulate(acc[t], a, bf[q * 4 + b], acc[t]);
                }
            }
        }
    }

    UNROLL for (int t = 0; t < TN; t++) {
        const int row = n0 + t * 8 + fm;
        const auto ev = acc[t].thread_elements();
        const float v0 = ev[0] * 0.0625f, v1 = ev[1] * 0.0625f;
        if (ACT) {
            const float u0 = simd_shuffle_xor(v0, 2), u1 = simd_shuffle_xor(v1, 2);
            if ((fm & 1) == 0) {
                if (int(fn) < m) {
                    const float gt = float(T(v0)), up = float(T(u0));
                    y[size_t(p0) * (OUT / 2) + row / 2] =
                        T(metal::precise::tanh(gt / prm[0]) * prm[0] * sigmoid_(gt) * metal::precise::tanh(up / prm[1]) * prm[1]);
                }
                if (int(fn) + 1 < m) {
                    const float gt = float(T(v1)), up = float(T(u1));
                    y[size_t(p1) * (OUT / 2) + row / 2] =
                        T(metal::precise::tanh(gt / prm[0]) * prm[0] * sigmoid_(gt) * metal::precise::tanh(up / prm[1]) * prm[1]);
                }
            }
        } else {
            if (int(fn) < m) y[size_t(p0) * OUT + row] = T(v0);
            if (int(fn) + 1 < m) y[size_t(p1) * OUT + row] = T(v1);
        }
    }
"""

_kernels: dict = {}
_prm_cache: dict = {}


def _kernel(name, inputs, outputs, source):
    if name not in _kernels:
        _kernels[name] = mx.fast.metal_kernel(name="locals_inkling_" + name, input_names=inputs, output_names=outputs,
                                              source=source, header=_HEADER)
    return _kernels[name]


def _prm(caps: Optional[Tuple[float, float]]) -> mx.array:
    key = caps or (1.0, 1.0)
    arr = _prm_cache.get(key)
    if arr is None:
        arr = _prm_cache[key] = mx.array(key, dtype=mx.float32)
    return arr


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
    """Whether both gate_up_proj and down_proj satisfy the MMA alignment/dtype contract for M >= 2."""
    if dtype == mx.float32 or M < 2:
        return False
    for lin in (experts.gate_up_proj, experts.down_proj):
        in_mul = 4 if getattr(lin, "mode", "nvfp4") == "mxfp8" else 8
        if (lin.weight.shape[2] * in_mul) % 128 != 0 or lin.weight.shape[1] % 32 != 0:
            return False
    return True


def xmm(lin, x: mx.array, table, pairs: int, k: int, per_pair: bool, caps: Optional[Tuple[float, float]] = None) -> mx.array:
    """``lin`` (a quantized SwitchLinear in NVFP4 or MXFP8) of the slots' pairs: (pairs, out), or with
    ``caps`` the softcapped SwiGLU of its interleaved gate and up rows, (pairs, out / 2)."""
    slot_e, slot_n, slot_p = table
    E, OUT, wrow = lin.weight.shape
    M = slot_p.shape[1]
    act = caps is not None
    prm = _prm(caps)
    out_shape = [(pairs, OUT // 2 if act else OUT)]
    mode = getattr(lin, "mode", "nvfp4")

    if mode == "mxfp8":
        IN = wrow * 4
        use_mma = x.dtype != mx.float32 and M >= 2 and IN % 128 == 0 and OUT % 32 == 0
        assert M <= 2 or use_mma, f"MXFP8 xmm with M={M} requires MMA-aligned dims (IN={IN}, OUT={OUT}, dtype={x.dtype})"
        if use_mma:
            nsg, tn = 4, 1
            n_tg = (OUT + 8 * tn * nsg - 1) // (8 * tn * nsg)
            return _kernel("xmm_mma_mxfp8", ["w", "sc", "x", "slot_e", "slot_n", "slot_p", "prm"], ["y"], _XMM_MMA_MXFP8_SRC)(
                inputs=[lin.weight, lin.scales, x, slot_e, slot_n, slot_p, prm],
                template=[("T", x.dtype), ("IN", IN), ("OUT", OUT), ("M", M), ("K", k),
                          ("XPAIR", per_pair), ("ACT", act), ("NSG", nsg), ("TN", tn)],
                grid=(n_tg * nsg * 32, slot_e.shape[0], 1), threadgroup=(nsg * 32, 1, 1),
                output_shapes=out_shape, output_dtypes=[x.dtype])[0]
        nsg, tn = 2, (2 if (M == 1 and OUT % 32 == 0) else 1)
        n_tg = (OUT + 8 * tn * nsg - 1) // (8 * tn * nsg)
        return _kernel("xmm_sc_mxfp8", ["w", "sc", "x", "slot_e", "slot_n", "slot_p", "prm"], ["y"], _XMM_SCALAR_MXFP8_SRC)(
            inputs=[lin.weight, lin.scales, x, slot_e, slot_n, slot_p, prm],
            template=[("T", x.dtype), ("IN", IN), ("OUT", OUT), ("M", M), ("K", k),
                      ("XPAIR", per_pair), ("ACT", act), ("NSG", nsg), ("TN", tn)],
            grid=(n_tg * nsg * 32, slot_e.shape[0], 1), threadgroup=(nsg * 32, 1, 1),
            output_shapes=out_shape, output_dtypes=[x.dtype])[0]

    IN = wrow * 8
    if x.dtype != mx.float32 and M >= 2 and IN % 128 == 0 and OUT % 32 == 0:
        nsg, tn = 4, 1
        n_tg = (OUT + 8 * tn * nsg - 1) // (8 * tn * nsg)
        return _kernel("xmm_hyb_nvfp4", ["w", "sc", "gs", "x", "slot_e", "slot_n", "slot_p", "prm"], ["y"], _XMM_HYBRID_NVFP4_SRC)(
            inputs=[lin.weight, lin.scales, lin.global_scale, x, slot_e, slot_n, slot_p, prm],
            template=[("T", x.dtype), ("IN", IN), ("OUT", OUT), ("M", M), ("K", k),
                      ("XPAIR", per_pair), ("ACT", act), ("NSG", nsg), ("TN", tn)],
            grid=(n_tg * nsg * 32, slot_e.shape[0], 1), threadgroup=(nsg * 32, 1, 1),
            output_shapes=out_shape, output_dtypes=[x.dtype])[0]

    return _kernel("xmm", ["w", "sc", "gs", "x", "slot_e", "slot_n", "slot_p", "prm"], ["y"], _XMM_SCALAR_SRC)(
        inputs=[lin.weight, lin.scales, lin.global_scale, x, slot_e, slot_n, slot_p, prm],
        template=[("T", x.dtype), ("IN", IN), ("OUT", OUT), ("M", M), ("K", k), ("XPAIR", per_pair), ("ACT", act)],
        grid=(OUT // 8 * 64, slot_e.shape[0], 1), threadgroup=(64, 1, 1),
        output_shapes=out_shape, output_dtypes=[x.dtype])[0]
