"""Inkling 2's draft model (the release's ``mtp.safetensors``, "DSpark"): up to 7 tokens ahead in one small pass.

Three dense layers over a block of 8 positions, the token to feed next and 7 masks, each position attending to the
whole block and to a context: what the target's stream held entering visits 5, 23 and 41 and at its output, for every
token the target has read, mixed per draft layer (``fuse_weight``) and normalized. The block's states go through the
target's own output layer, and a small recurrent head adds to each position's logits what the tokens drafted before it
make likely (``markov_head``), so the 7 are drafted in order.

The computation is mlx-vlm's ``speculative/drafters/inkling2_dspark`` (Apache-2.0, adapted there from vLLM's), for one
text, with the confidence of each drafted token returned too, and with the context kept apart from a draft: the
target's passes put it into three caches of the kinds the engine's are (``absorb``), which are entries of the model's
cache after its own, so prompt caches, checkpoints, batches and rewinds carry them (the draft model keeps 6.2 of 7
tokens of a tool call that writes a file with the whole prompt in its context, 2.8 with the reply alone).
"""

import os
from typing import List, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import KVCache, RotatingKVCache


_FOLD_GROUP = 64
_FOLD_BITS = 8
_LAYER_QUANT_MIN_H = 256
_MARKOV_NG = 256
_MARKOV_NSG = 8

_MARKOV_HEADER = """
#define UNROLL _Pragma("clang loop unroll(full)")
inline float sigmoid_(float x) { return 1.0f / (1.0f + metal::precise::exp(-x)); }
template <typename T> inline float4 load_f4_(const device T* p);
template <> inline float4 load_f4_<float>(const device float* p) { return *((const device packed_float4*)p); }
template <> inline float4 load_f4_<half>(const device half* p) { return float4(*((const device packed_half4*)p)); }
template <> inline float4 load_f4_<bfloat16_t>(const device bfloat16_t* p) {
    const uint2 u = *((const device packed_uint2*)p);
    return float4(as_type<float>(u.x << 16), as_type<float>(u.x & 0xffff0000u),
                  as_type<float>(u.y << 16), as_type<float>(u.y & 0xffff0000u));
}
"""

# Single-pass quantized vocab delta + base + fold_bias + softcap + online (max, argmax, sum_exp).
# Argmax is tracked on raw pre-softcap float32 logits (strictly monotone under tanh, immune to saturation ties);
# softmax normalization is tracked in float32 on softcapped logits via online logsumexp.
_MARKOV_STEP_SRC = """
    const uint tg = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lid = thread_index_in_simdgroup;
    if (cum_in[0] <= 0.0f || cum_in[0] <= prm[1]) {
        if (sg == 0 && lid == 0) {
            pz[tg] = -1e30f;
            pm[tg] = -1e30f;
            pv[tg] = 0;
            ps[tg] = 0.0f;
        }
        return;
    }
    const int V = w_shape[0];
    const float scap = prm[0];
    constexpr int GROW = K / 64;
    constexpr int WROW = BITS == 8 ? (K / 4) : (K / 8);
    constexpr int NW = (WROW + 31) / 32;

    float4 lx0[NW];
    float4 lx1[NW];
    float lx_sum[NW];
    UNROLL for (int c = 0; c < NW; c++) {
        const int wi = c * 32 + int(lid);
        if (wi < WROW) {
            if (BITS == 8) {
                const int k0 = wi * 4;
                lx0[c] = float4(float(latent[k0]), float(latent[k0 + 1]), float(latent[k0 + 2]), float(latent[k0 + 3]));
                lx_sum[c] = lx0[c].x + lx0[c].y + lx0[c].z + lx0[c].w;
            } else {
                const int k0 = wi * 8;
                lx0[c] = float4(float(latent[k0]), float(latent[k0 + 1]), float(latent[k0 + 2]), float(latent[k0 + 3]));
                lx1[c] = float4(float(latent[k0 + 4]), float(latent[k0 + 5]), float(latent[k0 + 6]), float(latent[k0 + 7]));
                lx_sum[c] = (lx0[c].x + lx0[c].y + lx0[c].z + lx0[c].w)
                          + (lx1[c].x + lx1[c].y + lx1[c].z + lx1[c].w);
            }
        } else {
            lx0[c] = float4(0.0f);
            lx1[c] = float4(0.0f);
            lx_sum[c] = 0.0f;
        }
    }

    float best_z = -1e30f;
    float best_m = -1e30f;
    int best_v = 0;
    float sum_e = 0.0f;

    const int stride = NG * NSG;
    for (int v = int(tg * NSG + sg); v < V; v += stride) {
        const device uint* wp = w + size_t(v) * WROW;
        const device ST* sp = scales + size_t(v) * GROW;
        const device ST* bp = biases + size_t(v) * GROW;
        float part = 0.0f;
        UNROLL for (int c = 0; c < NW; c++) {
            const int wi = c * 32 + int(lid);
            if (wi < WROW) {
                const uint u = wp[wi];
                if (BITS == 8) {
                    const int g = wi >> 4;
                    const float d4 = fma(float(u & 0xffu), lx0[c].x,
                                     fma(float((u >> 8) & 0xffu), lx0[c].y,
                                     fma(float((u >> 16) & 0xffu), lx0[c].z,
                                         float(u >> 24) * lx0[c].w)));
                    part = fma(d4, float(sp[g]), fma(lx_sum[c], float(bp[g]), part));
                } else {
                    const int g = wi >> 3;
                    const float d0 = fma(float(u & 0xfu), lx0[c].x,
                                     fma(float((u >> 4) & 0xfu), lx0[c].y,
                                     fma(float((u >> 8) & 0xfu), lx0[c].z,
                                         float((u >> 12) & 0xfu) * lx0[c].w)));
                    const float d1 = fma(float((u >> 16) & 0xfu), lx1[c].x,
                                     fma(float((u >> 20) & 0xfu), lx1[c].y,
                                     fma(float((u >> 24) & 0xfu), lx1[c].z,
                                         float((u >> 28) & 0xfu) * lx1[c].w)));
                    part = fma(d0 + d1, float(sp[g]), fma(lx_sum[c], float(bp[g]), part));
                }
            }
        }
        const float dot = simd_sum(part);
        if (lid == 0) {
            const float z = float(base_row[v]) + float(fold_bias[v]) + dot;
            const float lv = scap > 0.0f ? scap * metal::precise::tanh(z / scap) : z;
            if (sum_e == 0.0f || z > best_z || (z == best_z && v < best_v)) {
                best_z = z;
                best_v = v;
            }
            if (sum_e == 0.0f) {
                best_m = lv;
                sum_e = 1.0f;
            } else if (lv > best_m) {
                sum_e = fma(sum_e, metal::precise::exp(best_m - lv), 1.0f);
                best_m = lv;
            } else {
                sum_e += metal::precise::exp(lv - best_m);
            }
        }
    }

    threadgroup float tg_z[NSG];
    threadgroup float tg_m[NSG];
    threadgroup int tg_v[NSG];
    threadgroup float tg_s[NSG];
    if (lid == 0) {
        tg_z[sg] = best_z;
        tg_m[sg] = best_m;
        tg_v[sg] = best_v;
        tg_s[sg] = sum_e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lid == 0) {
        float fz = -1e30f, fm = -1e30f, fs = 0.0f;
        int fv = 0;
        for (int i = 0; i < NSG; i++) {
            const float si = tg_s[i];
            if (si == 0.0f) continue;
            const float zi = tg_z[i], mi = tg_m[i];
            const int vi = tg_v[i];
            if (fs == 0.0f || zi > fz || (zi == fz && vi < fv)) {
                fz = zi;
                fv = vi;
            }
            if (fs == 0.0f) {
                fm = mi;
                fs = si;
            } else if (mi > fm) {
                fs = fma(fs, metal::precise::exp(fm - mi), si);
                fm = mi;
            } else {
                fs += si * metal::precise::exp(mi - fm);
            }
        }
        pz[tg] = fz;
        pm[tg] = fm;
        pv[tg] = fv;
        ps[tg] = fs;
    }
"""

# Fast 8-bit Markov vocab kernel for K % 128 == 0: 8 lanes/row (4 rows/simdgroup), 128-bit uint4 loads,
# 3-xor sub-simdgroup reduce, and 4x parallel tanh/exp per simdgroup.
_MARKOV_STEP_Q8_FAST_SRC = """
    const uint tg = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lid = thread_index_in_simdgroup;
    if (cum_in[0] <= 0.0f || cum_in[0] <= prm[1]) {
        if (sg == 0 && lid == 0) { pz[tg] = -1e30f; pm[tg] = -1e30f; pv[tg] = 0; ps[tg] = 0.0f; }
        return;
    }
    const int V = w_shape[0];
    const float scap = prm[0];
    constexpr int WROW = K / 4;
    constexpr int GROW = K / 64;
    constexpr int NCHUNK = WROW / 32;
    const int r_in4 = int(lid) >> 3;
    const int sub = int(lid) & 7;

    float4 lx0[NCHUNK], lx1[NCHUNK], lx2[NCHUNK], lx3[NCHUNK];
    float lx_sum[NCHUNK];
    UNROLL for (int c = 0; c < NCHUNK; c++) {
        const int k0 = c * 128 + sub * 16;
        lx0[c] = float4(float(latent[k0 + 0]),  float(latent[k0 + 1]),  float(latent[k0 + 2]),  float(latent[k0 + 3]));
        lx1[c] = float4(float(latent[k0 + 4]),  float(latent[k0 + 5]),  float(latent[k0 + 6]),  float(latent[k0 + 7]));
        lx2[c] = float4(float(latent[k0 + 8]),  float(latent[k0 + 9]),  float(latent[k0 + 10]), float(latent[k0 + 11]));
        lx3[c] = float4(float(latent[k0 + 12]), float(latent[k0 + 13]), float(latent[k0 + 14]), float(latent[k0 + 15]));
        lx_sum[c] = (lx0[c].x + lx0[c].y + lx0[c].z + lx0[c].w) + (lx1[c].x + lx1[c].y + lx1[c].z + lx1[c].w)
                  + (lx2[c].x + lx2[c].y + lx2[c].z + lx2[c].w) + (lx3[c].x + lx3[c].y + lx3[c].z + lx3[c].w);
    }

    float best_z = -1e30f, best_m = -1e30f, sum_e = 0.0f;
    int best_v = 0;

    const int block_stride = NG * NSG * 32;
    const int base_start = int(tg * NSG + sg) * 32;
    for (int v0 = base_start; v0 < V; v0 += block_stride) {
        UNROLL for (int b = 0; b < 8; b++) {
            const int v = v0 + b * 4 + r_in4;
            if (v < V) {
                const device uint* wp = w + size_t(v) * WROW + sub * 4;
                const device ST* sp = scales + size_t(v) * GROW;
                const device ST* bp = biases + size_t(v) * GROW;
                float part = 0.0f;
                UNROLL for (int c = 0; c < NCHUNK; c++) {
                    const uint4 u = *((const device packed_uint4*)(wp + c * 32));
                    const int g = c * 2 + (sub >> 2);
                    const float d =
                        fma(float(u.x & 0xffu), lx0[c].x, fma(float((u.x >> 8) & 0xffu), lx0[c].y,
                        fma(float((u.x >> 16) & 0xffu), lx0[c].z, fma(float(u.x >> 24), lx0[c].w,
                        fma(float(u.y & 0xffu), lx1[c].x, fma(float((u.y >> 8) & 0xffu), lx1[c].y,
                        fma(float((u.y >> 16) & 0xffu), lx1[c].z, fma(float(u.y >> 24), lx1[c].w,
                        fma(float(u.z & 0xffu), lx2[c].x, fma(float((u.z >> 8) & 0xffu), lx2[c].y,
                        fma(float((u.z >> 16) & 0xffu), lx2[c].z, fma(float(u.z >> 24), lx2[c].w,
                        fma(float(u.w & 0xffu), lx3[c].x, fma(float((u.w >> 8) & 0xffu), lx3[c].y,
                        fma(float((u.w >> 16) & 0xffu), lx3[c].z, float(u.w >> 24) * lx3[c].w)))))))))))))));
                    part = fma(d, float(sp[g]), fma(lx_sum[c], float(bp[g]), part));
                }
                part += simd_shuffle_xor(part, 4);
                part += simd_shuffle_xor(part, 2);
                part += simd_shuffle_xor(part, 1);
                if (sub == 0) {
                    const float z = float(base_row[v]) + float(fold_bias[v]) + part;
                    const float lv = scap > 0.0f ? scap * metal::precise::tanh(z / scap) : z;
                    if (sum_e == 0.0f || z > best_z || (z == best_z && v < best_v)) { best_z = z; best_v = v; }
                    if (sum_e == 0.0f) { best_m = lv; sum_e = 1.0f; }
                    else if (lv > best_m) { sum_e = fma(sum_e, metal::precise::exp(best_m - lv), 1.0f); best_m = lv; }
                    else { sum_e += metal::precise::exp(lv - best_m); }
                }
            }
        }
    }
    for (ushort off = 16; off >= 8; off >>= 1) {
        const float oz = simd_shuffle_down(best_z, off), om = simd_shuffle_down(best_m, off), os = simd_shuffle_down(sum_e, off);
        const int ov = simd_shuffle_down(best_v, off);
        if (os > 0.0f) {
            if (sum_e == 0.0f || oz > best_z || (oz == best_z && ov < best_v)) { best_z = oz; best_v = ov; }
            if (sum_e == 0.0f) { best_m = om; sum_e = os; }
            else if (om > best_m) { sum_e = fma(sum_e, metal::precise::exp(best_m - om), os); best_m = om; }
            else { sum_e += os * metal::precise::exp(om - best_m); }
        }
    }
    threadgroup float tg_z[NSG], tg_m[NSG], tg_s[NSG];
    threadgroup int tg_v[NSG];
    if (lid == 0) { tg_z[sg] = best_z; tg_m[sg] = best_m; tg_v[sg] = best_v; tg_s[sg] = sum_e; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lid == 0) {
        float fz = -1e30f, fm = -1e30f, fs = 0.0f;
        int fv = 0;
        for (int i = 0; i < NSG; i++) {
            const float si = tg_s[i];
            if (si == 0.0f) continue;
            const float zi = tg_z[i], mi = tg_m[i];
            const int vi = tg_v[i];
            if (fs == 0.0f || zi > fz || (zi == fz && vi < fv)) { fz = zi; fv = vi; }
            if (fs == 0.0f) { fm = mi; fs = si; }
            else if (mi > fm) { fs = fma(fs, metal::precise::exp(fm - mi), si); fm = mi; }
            else { fs += si * metal::precise::exp(mi - fm); }
        }
        pz[tg] = fz; pm[tg] = fm; pv[tg] = fv; ps[tg] = fs;
    }
"""

# Step-0 Markov GRU (state == 0): reads only w1[anchor] and the second half of step_w_row.
_MARKOV_GRU_INIT_SRC = """
    const uint tg = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lid = thread_index_in_simdgroup;
    const int j = int(tg * 8 + sg);
    if (j >= K) return;
    const int tok = prev[0];
    const device T* emb = w1 + size_t(tok) * K;
    const device WT* wg = sw + size_t(j) * (2 * K) + K;
    const device WT* wc = sw + size_t(K + j) * (2 * K) + K;
    const device WT* wo = sw + size_t(2 * K + j) * (2 * K) + K;
    float dg = 0.0f, dc = 0.0f, do_ = 0.0f;
    for (int i = int(lid) * 4; i < K; i += 128) {
        const float4 e = load_f4_<T>(emb + i);
        dg += dot(e, load_f4_<WT>(wg + i));
        dc += dot(e, load_f4_<WT>(wc + i));
        do_ += dot(e, load_f4_<WT>(wo + i));
    }
    dg = simd_sum(dg);
    dc = simd_sum(dc);
    do_ = simd_sum(do_);
    if (lid == 0) {
        const float g_raw = float(T(dg + ctx[j]));
        const float c_raw = float(T(dc + ctx[K + j]));
        const float o_raw = float(T(do_ + ctx[2 * K + j]));
        const float g = float(T(sigmoid_(g_raw)));
        const float c = float(T(metal::precise::tanh(c_raw)));
        const float l = float(T(metal::precise::tanh(o_raw)));
        new_state[j] = T((1.0f - g) * c);
        latent[j] = T(l);
    }
"""

# Multi-TG fused reduce + next-step GRU: every TG reduces the 4 KB partial buffers from cache,
# tg 0 emits (tok, prob, cum_out), and all TGs skip the GRU on early-exit.
_MARKOV_REDUCE_GRU_SRC = """
    const uint tg = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lid = thread_index_in_simdgroup;
    float z = pz[tid], m = pm[tid], s = ps[tid];
    int v = pv[tid];
    for (ushort off = 16; off > 0; off >>= 1) {
        const float oz = simd_shuffle_down(z, off), om = simd_shuffle_down(m, off), os = simd_shuffle_down(s, off);
        const int ov = simd_shuffle_down(v, off);
        if (os > 0.0f) {
            if (s == 0.0f || oz > z || (oz == z && ov < v)) { z = oz; v = ov; }
            if (s == 0.0f) { m = om; s = os; }
            else if (om > m) { s = fma(s, metal::precise::exp(m - om), os); m = om; }
            else { s += os * metal::precise::exp(om - m); }
        }
    }
    threadgroup float tg_z[8], tg_m[8], tg_s[8];
    threadgroup int tg_v[8];
    if (lid == 0) { tg_z[sg] = z; tg_m[sg] = m; tg_v[sg] = v; tg_s[sg] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup int out_tok;
    threadgroup float out_cum;
    if (sg == 0 && lid == 0) {
        float fz = -1e30f, fm = -1e30f, fs = 0.0f;
        int fv = 0;
        for (int i = 0; i < 8; i++) {
            const float si = tg_s[i];
            if (si == 0.0f) continue;
            const float zi = tg_z[i], mi = tg_m[i];
            const int vi = tg_v[i];
            if (fs == 0.0f || zi > fz || (zi == fz && vi < fv)) { fz = zi; fv = vi; }
            if (fs == 0.0f) { fm = mi; fs = si; }
            else if (mi > fm) { fs = fma(fs, metal::precise::exp(fm - mi), si); fm = mi; }
            else { fs += si * metal::precise::exp(mi - fm); }
        }
        float p = 0.0f, nc = 0.0f;
        if (fs != 0.0f) {
            p = 1.0f / fs;
            const float c = cum_in[0] * p;
            nc = (p <= prm[2] || c <= prm[1]) ? 0.0f : c;
        } else {
            fv = 0;
        }
        out_tok = fv;
        out_cum = nc;
        if (tg == 0) {
            tok[0] = fv;
            prob[0] = p;
            cum_out[0] = nc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (out_cum <= 0.0f || out_cum <= prm[1]) return;
    const int j = int(tg * 8 + sg);
    if (j >= K) return;
    const device T* emb = w1 + size_t(out_tok) * K;
    const device WT* wg = sw + size_t(j) * (2 * K);
    const device WT* wc = sw + size_t(K + j) * (2 * K);
    const device WT* wo = sw + size_t(2 * K + j) * (2 * K);
    float dg = 0.0f, dc = 0.0f, do_ = 0.0f;
    for (int i = int(lid) * 4; i < K; i += 128) {
        const float4 sv = load_f4_<T>(state + i);
        const float4 ev = load_f4_<T>(emb + i);
        dg += dot(sv, load_f4_<WT>(wg + i)) + dot(ev, load_f4_<WT>(wg + K + i));
        dc += dot(sv, load_f4_<WT>(wc + i)) + dot(ev, load_f4_<WT>(wc + K + i));
        do_ += dot(sv, load_f4_<WT>(wo + i)) + dot(ev, load_f4_<WT>(wo + K + i));
    }
    dg = simd_sum(dg);
    dc = simd_sum(dc);
    do_ = simd_sum(do_);
    if (lid == 0) {
        const float g_raw = float(T(dg + ctx_next[j]));
        const float c_raw = float(T(dc + ctx_next[K + j]));
        const float o_raw = float(T(do_ + ctx_next[2 * K + j]));
        const float g = float(T(sigmoid_(g_raw)));
        const float c = float(T(metal::precise::tanh(c_raw)));
        const float l = float(T(metal::precise::tanh(o_raw)));
        const float sj = float(state[j]);
        new_state[j] = T(g * sj + (1.0f - g) * c);
        latent[j] = T(l);
    }
"""

_MARKOV_REDUCE_SRC = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lid = thread_index_in_simdgroup;
    float z = pz[tid];
    float m = pm[tid];
    int v = pv[tid];
    float s = ps[tid];
    for (ushort off = 16; off > 0; off >>= 1) {
        const float oz = simd_shuffle_down(z, off);
        const float om = simd_shuffle_down(m, off);
        const int ov = simd_shuffle_down(v, off);
        const float os = simd_shuffle_down(s, off);
        if (os > 0.0f) {
            if (s == 0.0f || oz > z || (oz == z && ov < v)) {
                z = oz;
                v = ov;
            }
            if (s == 0.0f) {
                m = om;
                s = os;
            } else if (om > m) {
                s = fma(s, metal::precise::exp(m - om), os);
                m = om;
            } else {
                s += os * metal::precise::exp(om - m);
            }
        }
    }
    threadgroup float tg_z[8];
    threadgroup float tg_m[8];
    threadgroup int tg_v[8];
    threadgroup float tg_s[8];
    if (lid == 0) {
        tg_z[sg] = z;
        tg_m[sg] = m;
        tg_v[sg] = v;
        tg_s[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lid == 0) {
        float fz = -1e30f, fm = -1e30f, fs = 0.0f;
        int fv = 0;
        for (int i = 0; i < 8; i++) {
            const float si = tg_s[i];
            if (si == 0.0f) continue;
            const float zi = tg_z[i], mi = tg_m[i];
            const int vi = tg_v[i];
            if (fs == 0.0f || zi > fz || (zi == fz && vi < fv)) {
                fz = zi;
                fv = vi;
            }
            if (fs == 0.0f) {
                fm = mi;
                fs = si;
            } else if (mi > fm) {
                fs = fma(fs, metal::precise::exp(fm - mi), si);
                fm = mi;
            } else {
                fs += si * metal::precise::exp(mi - fm);
            }
        }
        if (fs == 0.0f) {
            tok[0] = 0;
            prob[0] = 0.0f;
            cum_out[0] = 0.0f;
        } else {
            const float p = 1.0f / fs;
            const float nc = cum_in[0] * p;
            tok[0] = fv;
            prob[0] = p;
            cum_out[0] = (p <= prm[2] || nc <= prm[1]) ? 0.0f : nc;
        }
    }
"""

_MARKOV_KERNELS: dict = {}
_PRM_CACHE: dict = {}
_ONE_F32 = None


def _markov_kernel(name: str, inputs: list, outputs: list, src: str):
    if name not in _MARKOV_KERNELS:
        _MARKOV_KERNELS[name] = mx.fast.metal_kernel(
            name="locals_dspark_" + name,
            input_names=inputs,
            output_names=outputs,
            source=src,
            header=_MARKOV_HEADER,
        )
    return _MARKOV_KERNELS[name]


def _markov_prm(softcap: float, min_cum: float, min_p: float) -> mx.array:
    key = (softcap, min_cum, min_p)
    arr = _PRM_CACHE.get(key)
    if arr is None:
        arr = _PRM_CACHE[key] = mx.array([softcap, min_cum, min_p], dtype=mx.float32)
    return arr


def _markov_gru_init(prev: mx.array, w1: mx.array, sw: mx.array, ctx0: mx.array):
    k = w1.shape[1]
    ng = (k + 7) // 8
    kern = _markov_kernel("markov_gru_init", ["prev", "w1", "sw", "ctx"], ["new_state", "latent"], _MARKOV_GRU_INIT_SRC)
    return kern(
        inputs=[prev, w1, sw, ctx0],
        template=[("T", w1.dtype), ("WT", sw.dtype), ("K", k)],
        grid=(ng * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, k), (1, k)],
        output_dtypes=[w1.dtype, w1.dtype],
    )


def _markov_fused_step(latent: mx.array, base_row: mx.array, fold_bias: mx.array,
                       w: mx.array, scales: mx.array, biases: mx.array,
                       bits: int, softcap: float, cum_in: mx.array,
                       min_cum: float = 0.0, min_p: float = 0.0,
                       next_gru=None):
    k = latent.shape[-1]
    prm = _markov_prm(softcap, min_cum, min_p)
    if bits == 8 and k % 128 == 0:
        step = _markov_kernel("markov_step_q8", ["latent", "base_row", "fold_bias", "w", "scales", "biases", "cum_in", "prm"],
                              ["pz", "pm", "pv", "ps"], _MARKOV_STEP_Q8_FAST_SRC)
        tmpl = [("T", latent.dtype), ("ST", scales.dtype), ("K", k), ("NG", _MARKOV_NG), ("NSG", _MARKOV_NSG)]
    else:
        step = _markov_kernel("markov_step", ["latent", "base_row", "fold_bias", "w", "scales", "biases", "cum_in", "prm"],
                              ["pz", "pm", "pv", "ps"], _MARKOV_STEP_SRC)
        tmpl = [("T", latent.dtype), ("ST", scales.dtype), ("K", k), ("BITS", bits), ("NG", _MARKOV_NG), ("NSG", _MARKOV_NSG)]
    pz, pm, pv, ps = step(
        inputs=[latent, base_row, fold_bias, w, scales, biases, cum_in, prm],
        template=tmpl,
        grid=(_MARKOV_NG * _MARKOV_NSG * 32, 1, 1),
        threadgroup=(_MARKOV_NSG * 32, 1, 1),
        output_shapes=[(_MARKOV_NG,), (_MARKOV_NG,), (_MARKOV_NG,), (_MARKOV_NG,)],
        output_dtypes=[mx.float32, mx.float32, mx.int32, mx.float32],
    )
    if next_gru is not None:
        state, w1, sw, ctx_next = next_gru
        ng = (k + 7) // 8
        rg = _markov_kernel("markov_reduce_gru",
                            ["pz", "pm", "pv", "ps", "cum_in", "prm", "state", "w1", "sw", "ctx_next"],
                            ["tok", "prob", "cum_out", "new_state", "latent"], _MARKOV_REDUCE_GRU_SRC)
        return rg(
            inputs=[pz, pm, pv, ps, cum_in, prm, state, w1, sw, ctx_next],
            template=[("T", state.dtype), ("WT", sw.dtype), ("K", k)],
            grid=(ng * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1,), (1,), (1,), (1, k), (1, k)],
            output_dtypes=[mx.int32, mx.float32, mx.float32, state.dtype, state.dtype],
        )
    red = _markov_kernel("markov_reduce", ["pz", "pm", "pv", "ps", "cum_in", "prm"], ["tok", "prob", "cum_out"], _MARKOV_REDUCE_SRC)
    return red(
        inputs=[pz, pm, pv, ps, cum_in, prm],
        grid=(_MARKOV_NG, 1, 1),
        threadgroup=(_MARKOV_NG, 1, 1),
        output_shapes=[(1,), (1,), (1,)],
        output_dtypes=[mx.int32, mx.float32, mx.float32],
    )


def _stored(cache):
    """The keys and values written to ``cache`` (excludes unwritten padding rows)."""
    return cache.keys_and_values()


def _pack_linear(mods: list, quant_bits: int = 0, group_size: int = 64):
    """Concatenate linear weights vertically and optionally quantize for fast small-M reads."""
    w = mx.concatenate([m.weight for m in mods], axis=0) if len(mods) > 1 else mods[0].weight
    if quant_bits and w.shape[1] % group_size == 0:
        qw, sc, bi = mx.quantize(w, group_size=group_size, bits=quant_bits)
        mx.eval(qw, sc, bi)
        return (qw, sc, bi, group_size, quant_bits)
    mx.eval(w)
    return (w, None, None, 0, 0)


def _call_packed(x: mx.array, packed):
    w, sc, bi, gs, bits = packed
    if sc is not None:
        return mx.quantized_matmul(x, w, sc, bi, transpose=True, group_size=gs, bits=bits)
    return x @ w.T


class DraftAttention(nn.Module):
    def __init__(self, cfg: dict, local: bool):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.window = cfg["sliding_window_size"] if local else None
        self.base = cfg["rope_theta"]
        h = cfg["hidden_size"]
        self.q_proj = nn.Linear(h, self.heads * self.head_dim, bias=False)
        for name in ("k_proj", "v_proj", "k_proj_ctx", "v_proj_ctx"):
            setattr(self, name, nn.Linear(h, self.kv_heads * self.head_dim, bias=False))
        self.o_proj = nn.Linear(self.heads * self.head_dim, h, bias=False)
        for name in ("q_norm", "k_norm", "k_norm_ctx"):
            setattr(self, name, nn.RMSNorm(self.head_dim, eps=cfg["rms_norm_eps"]))
        self._qkv = self._kv_ctx = self._o = None

    def pack(self, quant_bits: int = 0) -> None:
        if self._qkv is not None:
            return
        object.__setattr__(self, "_qkv", _pack_linear([self.q_proj, self.k_proj, self.v_proj], quant_bits))
        object.__setattr__(self, "_kv_ctx", _pack_linear([self.k_proj_ctx, self.v_proj_ctx], quant_bits))
        object.__setattr__(self, "_o", _pack_linear([self.o_proj], quant_bits))
        if quant_bits:
            for name in ("q_proj", "k_proj", "v_proj", "k_proj_ctx", "v_proj_ctx", "o_proj"):
                setattr(self, name, None)

    def _split(self, x, heads):
        return x.reshape(*x.shape[:2], heads, self.head_dim).transpose(0, 2, 1, 3)

    def rope(self, x, offset):
        return mx.fast.rope(x, self.head_dim, traditional=False, base=self.base, scale=1.0, offset=offset)

    def absorb(self, context: mx.array, cache) -> None:
        """The context's keys and values into the cache, at the positions of its tokens (a row's own count: the
        cache's offset, one per row in a batch)."""
        if self._kv_ctx is not None:
            kv = _call_packed(context, self._kv_ctx)
            c = self.kv_heads * self.head_dim
            k_raw, v_raw = kv[..., :c], kv[..., c:]
        else:
            k_raw, v_raw = self.k_proj_ctx(context), self.v_proj_ctx(context)
        k = self.k_norm_ctx(self._split(k_raw, self.kv_heads))
        cache.update_and_fetch(self.rope(k, cache.offset), self._split(v_raw, self.kv_heads))

    def __call__(self, x: mx.array, cache) -> mx.array:
        """The block ``x`` over the cache's context and itself; the block's keys and values are not kept."""
        k, v = _stored(cache)
        offset = cache.offset
        if self._qkv is not None:
            qkv = _call_packed(x, self._qkv)
            nq = self.heads * self.head_dim
            nkv = self.kv_heads * self.head_dim
            q_raw, k_raw, v_raw = qkv[..., :nq], qkv[..., nq : nq + nkv], qkv[..., nq + nkv :]
        else:
            q_raw, k_raw, v_raw = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        q = self.rope(self.q_norm(self._split(q_raw, self.heads)), offset)
        k = mx.concatenate([k, self.rope(self.k_norm(self._split(k_raw, self.kv_heads)), offset)], axis=2)
        v = mx.concatenate([v, self._split(v_raw, self.kv_heads)], axis=2)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim**-0.5, mask=None)
        flat = out.transpose(0, 2, 1, 3).reshape(*x.shape[:2], -1)
        return _call_packed(flat, self._o) if self._o is not None else self.o_proj(flat)


class DraftMLP(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        h, m = cfg["hidden_size"], cfg["intermediate_size"]
        self.gate_proj, self.up_proj, self.down_proj = nn.Linear(h, m, bias=False), nn.Linear(h, m, bias=False), nn.Linear(m, h, bias=False)
        self._m = m
        self._gu = self._dn = None

    def pack(self, quant_bits: int = 0) -> None:
        if self._gu is not None:
            return
        object.__setattr__(self, "_gu", _pack_linear([self.gate_proj, self.up_proj], quant_bits))
        object.__setattr__(self, "_dn", _pack_linear([self.down_proj], quant_bits))
        if quant_bits:
            for name in ("gate_proj", "up_proj", "down_proj"):
                setattr(self, name, None)

    def __call__(self, x: mx.array) -> mx.array:
        if self._gu is not None:
            gu = _call_packed(x, self._gu).astype(mx.float32)
            gate, up = gu[..., : self._m], gu[..., self._m :]
            return _call_packed((nn.silu(gate) * up).astype(x.dtype), self._dn)
        gate, up = self.gate_proj(x).astype(mx.float32), self.up_proj(x).astype(mx.float32)
        return self.down_proj((nn.silu(gate) * up).astype(x.dtype))


class DraftLayer(nn.Module):
    def __init__(self, cfg: dict, index: int):
        super().__init__()
        for name in ("input_layernorm", "post_attention_layernorm", "dflare_norm"):
            setattr(self, name, nn.RMSNorm(cfg["hidden_size"], eps=cfg["rms_norm_eps"]))
        self.self_attn = DraftAttention(cfg, index in cfg["local_layer_ids"])
        self.mlp = DraftMLP(cfg)

    def pack(self, quant_bits: int = 0) -> None:
        self.self_attn.pack(quant_bits)
        self.mlp.pack(quant_bits)

    def __call__(self, x, residual, cache, mlp_slice: Optional[slice] = None):
        # (the sums in float32, the residual stream kept in the model's type)
        summed = x if residual is None else x.astype(mx.float32) + residual.astype(mx.float32)
        residual = summed.astype(x.dtype)
        x = self.self_attn(self.input_layernorm(summed).astype(x.dtype), cache)
        summed = x.astype(mx.float32) + residual.astype(mx.float32)
        if mlp_slice is not None:
            summed = summed[:, mlp_slice]
        return self.mlp(self.post_attention_layernorm(summed).astype(x.dtype)), summed.astype(x.dtype)


class MarkovHead(nn.Module):
    def __init__(self, cfg: dict, vocab: int):
        super().__init__()
        rank, h = cfg["markov_rank"], cfg["hidden_size"]
        self.markov_w1 = nn.Embedding(vocab, rank)
        self.rnn_proj = nn.Linear(2 * rank + 2 * h, 3 * rank)
        self.hidden_out = nn.Linear(rank, h)
        self.dflare_norm = nn.RMSNorm(h, eps=cfg["rms_norm_eps"])
        self._ctx_w = self._step_w = self._step_w_row = self._rnn_b = self._step_fn = None

    def pack(self) -> None:
        rank = self.markov_w1.weight.shape[1]
        ctx_w = self.rnn_proj.weight[:, 2 * rank :].astype(mx.float32).T
        step_w_row = mx.contiguous(self.rnn_proj.weight[:, : 2 * rank])
        step_w = step_w_row.astype(mx.float32).T
        rnn_b = self.rnn_proj.bias.astype(mx.float32)
        mx.eval(ctx_w, step_w_row, step_w, rnn_b)
        object.__setattr__(self, "_ctx_w", ctx_w)
        object.__setattr__(self, "_step_w_row", step_w_row)
        object.__setattr__(self, "_step_w", step_w)
        object.__setattr__(self, "_rnn_b", rnn_b)
        w1 = self.markov_w1.weight

        @mx.compile
        def step_fn(state, prev, ctx):
            inputs = mx.concatenate([state, w1[prev]], axis=-1)
            raw = (inputs.astype(mx.float32) @ step_w + ctx).astype(state.dtype)
            gate, cand, out = mx.split(raw, 3, axis=-1)
            gate = mx.sigmoid(gate.astype(mx.float32)).astype(state.dtype)
            cand = mx.tanh(cand.astype(mx.float32)).astype(state.dtype)
            return gate * state + (1 - gate) * cand, mx.tanh(out.astype(mx.float32)).astype(state.dtype)

        object.__setattr__(self, "_step_fn", step_fn)

    def context(self, hidden: mx.array, f_rnn: mx.array) -> mx.array:
        inputs = mx.concatenate([hidden, mx.broadcast_to(f_rnn, hidden.shape)], axis=-1)
        if self._ctx_w is not None:
            return inputs.astype(mx.float32) @ self._ctx_w + self._rnn_b
        rank = self.markov_w1.weight.shape[1]
        return inputs.astype(mx.float32) @ self.rnn_proj.weight[:, 2 * rank :].astype(mx.float32).T + self.rnn_proj.bias.astype(mx.float32)

    def step(self, state: mx.array, previous: mx.array, context: mx.array):
        """The state after ``previous``, and what the head adds to the hidden state of the position (rank-256 latent
        through ``hidden_out``; the caller takes it through the output layer, or through the two folded: Drafter)."""
        if self._step_fn is not None:
            return self._step_fn(state, previous, context)
        rank = state.shape[-1]
        inputs = mx.concatenate([state, self.markov_w1(previous)], axis=-1)
        raw = (inputs.astype(mx.float32) @ self.rnn_proj.weight[:, : 2 * rank].astype(mx.float32).T + context).astype(state.dtype)
        gate, candidate, output = mx.split(raw, 3, axis=-1)
        gate = mx.sigmoid(gate.astype(mx.float32)).astype(state.dtype)
        candidate = mx.tanh(candidate.astype(mx.float32)).astype(state.dtype)
        return gate * state + (1 - gate) * candidate, mx.tanh(output.astype(mx.float32)).astype(state.dtype)


class Drafter(nn.Module):
    def __init__(self, cfg: dict, vocab: int, unpadded: int, softcap: float = 30.0):
        super().__init__()
        self.cfg, self.unpadded, self.softcap = dict(cfg), unpadded, softcap
        self.block = cfg["block_size"]
        self.layers = [DraftLayer(cfg, i) for i in range(cfg["num_hidden_layers"])]
        self.norm = nn.RMSNorm(cfg["hidden_size"], eps=cfg["rms_norm_eps"])
        self.markov_head = MarkovHead(cfg, vocab)
        self.fuse_weight = mx.zeros((cfg["num_hidden_layers"] + 1, len(cfg["target_layer_ids"])))
        self.mask_embed = mx.zeros((cfg["hidden_size"],))
        self._fold = None
        self._alpha = None

    @property
    def visits(self) -> List[int]:
        return list(self.cfg["target_layer_ids"])

    def bind(self, target) -> "Drafter":
        """Fold the recurrent head's projection into the target's output layer (8-bit when ``markov_rank`` is a
        multiple of ``_FOLD_GROUP``, else ``dtype``)."""
        object.__setattr__(self, "_target", target)
        head = target.lm_head
        proj = self.markov_head.hidden_out.weight.astype(mx.float32)
        bias = self.markov_head.hidden_out.bias.astype(mx.float32)
        dtype = self.markov_head.hidden_out.weight.dtype
        quant = proj.shape[1] % _FOLD_GROUP == 0
        ws, bs = [], []
        for a in range(0, self.unpadded, 8192):
            rows = slice(a, min(a + 8192, self.unpadded))
            w = head.weight[rows]
            if isinstance(head, nn.QuantizedLinear):
                w = mx.dequantize(w, head.scales[rows], head.biases[rows] if "biases" in head else None,
                                  group_size=head.group_size, bits=head.bits, mode=head.mode)
            w = w.astype(mx.float32)
            p = w @ proj
            # Quantize in model dtype (e.g. bf16) so scales/biases match lm_head's dtype (-3.2 MB VRAM,
            # -22.5 MB DRAM/draft; max_prob_diff < 1e-4 vs float32 scales, covered by unit test).
            ws.append(mx.quantize(p.astype(dtype), group_size=_FOLD_GROUP, bits=_FOLD_BITS) if quant else p.astype(dtype))
            bs.append((w @ bias).astype(dtype))
            mx.eval(ws[-1], bs[-1])
        if quant:
            fold = tuple(mx.concatenate(p) for p in zip(*ws)) + (mx.concatenate(bs),)
        else:
            fold = (mx.concatenate(ws), None, None, mx.concatenate(bs))
        mx.eval(*(a for a in fold if a is not None))
        object.__setattr__(self, "_fold", fold)
        alpha = mx.softmax(self.fuse_weight.astype(mx.float32), axis=-1).astype(dtype).astype(mx.float32)
        mx.eval(alpha)
        object.__setattr__(self, "_alpha", alpha)
        self.markov_head.pack()
        h, m = self.cfg["hidden_size"], self.cfg["intermediate_size"]
        # Dense packed DraftLayers by default (exact numerics); opt-in 8-bit via LOCALS_INKLING_DRAFT_Q8=1 (-245 MB VRAM).
        want_q8 = os.environ.get("LOCALS_INKLING_DRAFT_Q8", "0") == "1"
        layer_bits = 8 if (want_q8 and h >= _LAYER_QUANT_MIN_H and h % 64 == 0 and m % 64 == 0) else 0
        for layer in self.layers:
            layer.pack(quant_bits=layer_bits)
        return self

    def make_cache(self) -> list:
        return [KVCache() if l.self_attn.window is None else RotatingKVCache(max_size=l.self_attn.window, keep=0) for l in self.layers]

    def mix(self, feats: mx.array, row: int, norm) -> mx.array:
        """The context a draft layer (or the head, row -1) reads: the tapped states weighted and normalized.
        ``feats``: (1, n, taps, hidden)."""
        alpha = self._alpha
        if alpha is None:
            alpha = mx.softmax(self.fuse_weight.astype(mx.float32), axis=-1).astype(feats.dtype).astype(mx.float32)
        mixed = mx.sum(feats.astype(mx.float32) * alpha[row][None, None, :, None], axis=2)
        return norm(mixed).astype(feats.dtype)

    def absorb(self, feats: mx.array, cache: list) -> None:
        """What the target's pass left for its tokens, (rows, tokens, taps, hidden), into the draft caches: after
        every pass of the target, a prompt's chunk or a step, so the caches hold what the target's do."""
        for i, (layer, entry) in enumerate(zip(self.layers, cache)):
            layer.self_attn.absorb(self.mix(feats, i, layer.dflare_norm), entry)
        cache[0].ink_feats = feats  # (the last token's, for the recurrent head: locals.inkling.rewind cuts it too)

    def draft(self, anchor: int, cache: list, count: Optional[int] = None,
              min_p1: float = 0.0, min_cum: float = 0.0, per_step_min_p: float = 0.0):
        """``count`` tokens after ``anchor`` (the token the target reads next; at most 7), greedy, and each one's
        probability under the draft model; None where the caches hold no pass to draft from. One text.
        When ``min_p1`` / ``min_cum`` / ``per_step_min_p`` are set, steps after the confidence drops below threshold
        early-exit on GPU (emitting prob 0.0) without reading ``_fold``."""
        count = self.block - 1 if count is None else count
        feats = getattr(cache[0], "ink_feats", None)
        if feats is None or feats.shape[0] != 1 or feats.shape[1] < 1 or not 0 < count < self.block:
            return None
        target = self._target
        embed = target.model.language_model.embed(mx.array([[anchor]], dtype=mx.int32))
        masks = mx.broadcast_to(self.mask_embed.astype(embed.dtype), (1, self.block - 1, embed.shape[-1]))
        x, residual = mx.concatenate([embed, masks], axis=1), None  # (the whole trained block, whatever the count)
        last = len(self.layers) - 1
        for i, (layer, entry) in enumerate(zip(self.layers, cache)):
            x, residual = layer(x, residual, entry, slice(1, count + 1) if i == last else None)
        x = self.norm(x.astype(mx.float32) + residual.astype(mx.float32)).astype(embed.dtype)
        ctx = self.markov_head.context(x, self.mix(feats[:, -1:], -1, self.markov_head.dflare_norm))
        state = mx.zeros((1, self.cfg["markov_rank"]), x.dtype)
        w, scales, biases, bias = self._fold
        if scales is not None and mx.metal.is_available():
            global _ONE_F32
            if _ONE_F32 is None:
                _ONE_F32 = mx.array([1.0], dtype=mx.float32)
            base = target.lm_head(x).astype(x.dtype)[0]
            prev, tokens, probs, cum = mx.array([anchor], dtype=mx.int32), [], [], _ONE_F32
            sw = self.markov_head._step_w_row
            w1 = self.markov_head.markov_w1.weight
            use_fused_gru = sw is not None and w1.dtype == x.dtype and self.cfg["markov_rank"] % 8 == 0
            if use_fused_gru:
                state, latent = _markov_gru_init(prev, w1, sw, ctx[0, 0])
                for i in range(count):
                    step_p = max(per_step_min_p, min_p1 if i == 0 else 0.0)
                    if i + 1 < count:
                        prev, prob, cum, state, latent = _markov_fused_step(
                            latent, base[i], bias, w, scales, biases, _FOLD_BITS, float(self.softcap),
                            cum, min_cum, step_p, next_gru=(state, w1, sw, ctx[0, i + 1]),
                        )
                    else:
                        prev, prob, cum = _markov_fused_step(
                            latent, base[i], bias, w, scales, biases, _FOLD_BITS, float(self.softcap),
                            cum, min_cum, step_p,
                        )
                    tokens.append(prev)
                    probs.append(prob)
            else:
                for i in range(count):
                    state, latent = self.markov_head.step(state, prev, ctx[:, i])
                    step_p = max(per_step_min_p, min_p1 if i == 0 else 0.0)
                    prev, prob, cum = _markov_fused_step(
                        latent, base[i], bias, w, scales, biases, _FOLD_BITS, float(self.softcap),
                        cum, min_cum, step_p,
                    )
                    tokens.append(prev)
                    probs.append(prob)
            return mx.concatenate(tokens), mx.concatenate(probs)
        base = target.lm_head(x).astype(x.dtype)[0, :, : self.unpadded] + bias
        # (the recurrent head moves a position's logits by what was drafted before it, and far: applied to the 64
        # tokens the block favours alone, the target kept 3.5 of 7 tokens where it keeps 6.2)
        prev, tokens, rows = mx.array([anchor], dtype=mx.int32), [], []
        for i in range(count):
            state, latent = self.markov_head.step(state, prev, ctx[:, i])
            delta = (mx.quantized_matmul(latent, w, scales, biases, transpose=True, group_size=_FOLD_GROUP, bits=_FOLD_BITS)
                     if scales is not None else latent @ w.T)
            logits = base[i] + delta
            prev = mx.argmax(logits, axis=-1).astype(mx.int32)
            rows.append(logits)
            tokens.append(prev)
        logits = mx.concatenate(rows).astype(mx.float32)
        if self.softcap:
            logits = self.softcap * mx.tanh(logits / self.softcap)
        return mx.concatenate(tokens), mx.exp(mx.max(logits, axis=-1) - mx.logsumexp(logits, axis=-1))
