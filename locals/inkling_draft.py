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
from mlx_lm.models.cache import BatchRotatingKVCache, KVCache, RotatingKVCache


_FOLD_GROUP = 64
_FOLD_BITS = 8
_FOLD_TILE = 8192
_LAYER_QUANT_MIN_H = 256
_MARKOV_NG = 256
_MARKOV_NSG = 8

_MARKOV_HEADER = """
#define UNROLL _Pragma("clang loop unroll(full)")
constant constexpr uint FP32_U23_MAGIC = 0x4B000000u;
constant constexpr float FP32_U23_BIAS = 8388608.0f;
constant constexpr float TANH_CLAMP = 10.0f;
constant constexpr float EXP_CUTOFF = 18.0f;
#define U4F(w, s) (as_type<float>(FP32_U23_MAGIC | (((w) >> (s)) & 0xfu)) - FP32_U23_BIAS)
inline float sigmoid_(float x) { return 1.0f / (1.0f + metal::precise::exp(-x)); }
template <typename T> inline float4 load_f4_(const device T* p);
template <> inline float4 load_f4_<float>(const device float* p) { return *((const device packed_float4*)p); }
template <> inline float4 load_f4_<half>(const device half* p) { return float4(*((const device packed_half4*)p)); }
template <> inline float4 load_f4_<bfloat16_t>(const device bfloat16_t* p) {
    const ushort4 u = ushort4(*((const device packed_ushort4*)p));
    return float4(as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16),
                  as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16));
}

struct Top1 { float z; float m; float s; int v; };

inline Top1 top1_empty_() { return {-1e30f, -1e30f, 0.0f, 0}; }

inline Top1 top1_push_(Top1 a, float z, int v, float scap) {
    if (isnan(z)) return a;
    const float lv = scap > 0.0f ? scap * metal::fast::tanh(clamp(z / scap, -TANH_CLAMP, TANH_CLAMP)) : z;
    if (!(a.s > 0.0f) || z > a.z || (z == a.z && v < a.v)) { a.z = z; a.v = v; }
    if (!(a.s > 0.0f)) { a.m = lv; a.s = 1.0f; }
    else if (lv > a.m) { a.s = fma(a.s, metal::precise::exp(a.m - lv), 1.0f); a.m = lv; }
    else if (lv > a.m - EXP_CUTOFF) { a.s += metal::fast::exp(lv - a.m); }
    return a;
}

inline Top1 top1_merge_(Top1 a, Top1 b) {
    if (!(b.s > 0.0f)) return a;
    if (!(a.s > 0.0f)) return b;
    if (b.z > a.z || (b.z == a.z && b.v < a.v)) { a.z = b.z; a.v = b.v; }
    if (b.m > a.m) { a.s = fma(a.s, metal::precise::exp(a.m - b.m), b.s); a.m = b.m; }
    else { a.s += b.s * metal::precise::exp(b.m - a.m); }
    return a;
}

template <typename T>
inline float2 gru_cell_(float dg, float dc, float do_, float cg, float cc, float co, float sj) {
    const float g = float(T(sigmoid_(float(T(dg + cg)))));
    const float c = float(T(metal::precise::tanh(float(T(dc + cc)))));
    const float l = float(T(metal::precise::tanh(float(T(do_ + co)))));
    return float2(g * sj + (1.0f - g) * c, l);
}
"""

_MARKOV_STEP_TG_TAIL = """
    threadgroup float tg_z[NSG], tg_m[NSG], tg_s[NSG];
    threadgroup int tg_v[NSG];
    if (lid == 0) { tg_z[sg] = acc.z; tg_m[sg] = acc.m; tg_v[sg] = acc.v; tg_s[sg] = acc.s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lid == 0) {
        Top1 fin = top1_empty_();
        for (int i = 0; i < NSG; i++) fin = top1_merge_(fin, {tg_z[i], tg_m[i], tg_s[i], tg_v[i]});
        pz[tg] = fin.z; pm[tg] = fin.m; pv[tg] = fin.v; ps[tg] = fin.s;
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
        if (sg == 0 && lid == 0) { pz[tg] = -1e30f; pm[tg] = -1e30f; pv[tg] = 0; ps[tg] = 0.0f; }
        return;
    }
    const int V = w_shape[0];
    const float scap = prm[0];
    constexpr int GROW = K / 64;
    constexpr int WROW = BITS == 8 ? (K / 4) : (K / 8);
    constexpr int NW = (WROW + 31) / 32;

    float4 lx0[NW], lx1[NW];
    float lx_sum[NW];
    UNROLL for (int c = 0; c < NW; c++) {
        const int wi = c * 32 + int(lid);
        if (wi < WROW) {
            if constexpr (BITS == 8) {
                lx0[c] = load_f4_<T>(latent + wi * 4);
                lx_sum[c] = lx0[c].x + lx0[c].y + lx0[c].z + lx0[c].w;
            } else {
                lx0[c] = load_f4_<T>(latent + wi * 8);
                lx1[c] = load_f4_<T>(latent + wi * 8 + 4);
                lx_sum[c] = (lx0[c].x + lx0[c].y + lx0[c].z + lx0[c].w)
                          + (lx1[c].x + lx1[c].y + lx1[c].z + lx1[c].w);
            }
        } else {
            lx0[c] = float4(0.0f); lx1[c] = float4(0.0f); lx_sum[c] = 0.0f;
        }
    }

    Top1 acc = top1_empty_();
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
                if constexpr (BITS == 8) {
                    const int g = wi >> 4;
                    const float d4 = dot(float4(as_type<uchar4>(u)), lx0[c]);
                    part = fma(d4, float(sp[g]), fma(lx_sum[c], float(bp[g]), part));
                } else {
                    const int g = wi >> 3;
                    const float d0 = fma(U4F(u, 0), lx0[c].x,
                                     fma(U4F(u, 4), lx0[c].y,
                                     fma(U4F(u, 8), lx0[c].z,
                                         U4F(u, 12) * lx0[c].w)));
                    const float d1 = fma(U4F(u, 16), lx1[c].x,
                                     fma(U4F(u, 20), lx1[c].y,
                                     fma(U4F(u, 24), lx1[c].z,
                                         U4F(u, 28) * lx1[c].w)));
                    part = fma(d0 + d1, float(sp[g]), fma(lx_sum[c], float(bp[g]), part));
                }
            }
        }
        const float dot = simd_sum(part);
        if (lid == 0) acc = top1_push_(acc, float(base_row[v]) + float(fold_bias[v]) + dot, v, scap);
    }
""" + _MARKOV_STEP_TG_TAIL

# Fast 8-bit Markov vocab kernel for K % 128 == 0: 8 lanes/row (4 rows/simdgroup), 128-bit uint4 loads,
# 3-xor sub-simdgroup reduce (uniform across each 8-lane row subgroup), and 4x parallel tanh/exp per simdgroup.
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
        lx0[c] = load_f4_<T>(latent + k0 + 0);
        lx1[c] = load_f4_<T>(latent + k0 + 4);
        lx2[c] = load_f4_<T>(latent + k0 + 8);
        lx3[c] = load_f4_<T>(latent + k0 + 12);
        lx_sum[c] = (lx0[c].x + lx0[c].y + lx0[c].z + lx0[c].w) + (lx1[c].x + lx1[c].y + lx1[c].z + lx1[c].w)
                  + (lx2[c].x + lx2[c].y + lx2[c].z + lx2[c].w) + (lx3[c].x + lx3[c].y + lx3[c].z + lx3[c].w);
    }

    Top1 acc = top1_empty_();
    const int block_stride = NG * NSG * 32;
    const int base_start = int(tg * NSG + sg) * 32;
    for (int v0 = base_start; v0 < V; v0 += block_stride) {
        UNROLL for (int b = 0; b < 8; b++) {
            const int v = v0 + b * 4 + r_in4;  // uniform across all 8 lanes (sub=0..7) sharing xor partner masks 4,2,1
            if (v < V) {
                const device uint* wp = w + size_t(v) * WROW + sub * 4;
                const device ST* sp = scales + size_t(v) * GROW;
                const device ST* bp = biases + size_t(v) * GROW;
                float part = 0.0f;
                UNROLL for (int c = 0; c < NCHUNK; c++) {
                    const uint4 u = *((const device packed_uint4*)(wp + c * 32));
                    const int g = c * 2 + (sub >> 2);
                    const float d = dot(float4(as_type<uchar4>(u.x)), lx0[c])
                                  + dot(float4(as_type<uchar4>(u.y)), lx1[c])
                                  + dot(float4(as_type<uchar4>(u.z)), lx2[c])
                                  + dot(float4(as_type<uchar4>(u.w)), lx3[c]);
                    part = fma(d, float(sp[g]), fma(lx_sum[c], float(bp[g]), part));
                }
                part += simd_shuffle_xor(part, 4);
                part += simd_shuffle_xor(part, 2);
                part += simd_shuffle_xor(part, 1);
                if (sub == 0) acc = top1_push_(acc, float(base_row[v]) + float(fold_bias[v]) + part, v, scap);
            }
        }
    }
    for (ushort off = 16; off >= 8; off >>= 1) {
        acc = top1_merge_(acc, {simd_shuffle_down(acc.z, off), simd_shuffle_down(acc.m, off),
                                simd_shuffle_down(acc.s, off), simd_shuffle_down(acc.v, off)});
    }
""" + _MARKOV_STEP_TG_TAIL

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
    dg = simd_sum(dg); dc = simd_sum(dc); do_ = simd_sum(do_);
    if (lid == 0) {
        const float2 sl = gru_cell_<T>(dg, dc, do_, ctx[j], ctx[K + j], ctx[2 * K + j], 0.0f);
        new_state[j] = T(sl.x);
        latent[j] = T(sl.y);
    }
"""

def _markov_reduce_head(has_gru: bool) -> str:
    tg_decl = "    threadgroup int out_tok;\n    threadgroup float out_cum;\n" if has_gru else ""
    tg_save = "        out_tok = fv;\n        out_cum = nc;\n" if has_gru else ""
    return f"""
    constexpr int R_NSG = NG / 32;
    const uint tg = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lid = thread_index_in_simdgroup;
    Top1 acc = {{pz[tid], pm[tid], ps[tid], pv[tid]}};
    for (ushort off = 16; off > 0; off >>= 1) {{
        acc = top1_merge_(acc, {{simd_shuffle_down(acc.z, off), simd_shuffle_down(acc.m, off),
                                simd_shuffle_down(acc.s, off), simd_shuffle_down(acc.v, off)}});
    }}
    threadgroup float tg_z[R_NSG], tg_m[R_NSG], tg_s[R_NSG];
    threadgroup int tg_v[R_NSG];
    if (lid == 0) {{ tg_z[sg] = acc.z; tg_m[sg] = acc.m; tg_v[sg] = acc.v; tg_s[sg] = acc.s; }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
{tg_decl}    if (sg == 0 && lid == 0) {{
        Top1 fin = top1_empty_();
        for (int i = 0; i < R_NSG; i++) fin = top1_merge_(fin, {{tg_z[i], tg_m[i], tg_s[i], tg_v[i]}});
        float p = 0.0f, nc = 0.0f;
        int fv = 0;
        if (fin.s > 0.0f) {{
            fv = fin.v;
            p = 1.0f / fin.s;
            const float c = cum_in[0] * p;
            nc = (p <= prm[2] || c <= prm[1]) ? 0.0f : c;
        }}
{tg_save}        if (tg == 0) {{ tok[0] = fv; prob[0] = p; cum_out[0] = nc; }}
    }}
"""


_MARKOV_REDUCE_SRC = _markov_reduce_head(False)

# Multi-TG fused reduce + next-step GRU: all TGs skip the GRU on early-exit.
_MARKOV_REDUCE_GRU_SRC = _markov_reduce_head(True) + """
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (out_cum <= 0.0f || out_cum <= prm[1]) return;
    const int j = int(tg * R_NSG + sg);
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
    dg = simd_sum(dg); dc = simd_sum(dc); do_ = simd_sum(do_);
    if (lid == 0) {
        const float2 sl = gru_cell_<T>(dg, dc, do_, ctx_next[j], ctx_next[K + j], ctx_next[2 * K + j], float(state[j]));
        new_state[j] = T(sl.x);
        latent[j] = T(sl.y);
    }
"""

_DFLARE_MIX_NORM_SRC = """
    constexpr int NS = TG / 32;
    constexpr int D4 = D / 4;
    constexpr int P4 = (D4 + TG - 1) / TG;
    const uint t = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tok_idx = threadgroup_position_in_grid.y;
    const uint z = threadgroup_position_in_grid.z;
    const uint row = uint(R_OFF) + z;
    float a[NTAPS];
    UNROLL for (int k = 0; k < NTAPS; k++) a[k] = alpha[row * uint(NTAPS) + uint(k)];
    const device T* fbase = feats + size_t(tok_idx) * size_t(NTAPS * D);
    const device WT* nw = norm_w + size_t(W_ROW ? row : 0u) * size_t(D);
    float4 vals[P4];
    float sq = 0.0f;
    UNROLL for (int c = 0; c < P4; c++) {
        const int i4 = int(t) + c * TG;
        if (i4 < D4) {
            const int d = i4 * 4;
            float4 m = load_f4_<T>(fbase + d) * a[0];
            UNROLL for (int k = 1; k < NTAPS; k++) m = fma(load_f4_<T>(fbase + size_t(k) * size_t(D) + d), a[k], m);
            vals[c] = m;
            sq += dot(m, m);
        } else {
            vals[c] = float4(0.0f);
        }
    }
    threadgroup float buf[NS];
    const float ssum = simd_sum(sq);
    if (lane == 0) buf[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = simd_sum((t < uint(NS)) ? buf[t] : 0.0f);
    if (t == 0) buf[0] = metal::rsqrt(tot / float(D) + prm[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = buf[0];
    const size_t ntok = size_t(feats_shape[0]) * size_t(feats_shape[1]);
    device T* obase = out + (size_t(z) * ntok + size_t(tok_idx)) * size_t(D);
    UNROLL for (int c = 0; c < P4; c++) {
        const int i4 = int(t) + c * TG;
        if (i4 < D4) {
            const int d = i4 * 4;
            const float4 r = vals[c] * (scale * load_f4_<WT>(nw + d));
            obase[d + 0] = T(r.x);
            obase[d + 1] = T(r.y);
            obase[d + 2] = T(r.z);
            obase[d + 3] = T(r.w);
        }
    }
"""

_INK_FEATS_TAIL = 32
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
        r_nsg = _MARKOV_NG // 32
        ng = (k + r_nsg - 1) // r_nsg
        rg = _markov_kernel("markov_reduce_gru",
                            ["pz", "pm", "pv", "ps", "cum_in", "prm", "state", "w1", "sw", "ctx_next"],
                            ["tok", "prob", "cum_out", "new_state", "latent"], _MARKOV_REDUCE_GRU_SRC)
        return rg(
            inputs=[pz, pm, pv, ps, cum_in, prm, state, w1, sw, ctx_next],
            template=[("T", state.dtype), ("WT", sw.dtype), ("K", k), ("NG", _MARKOV_NG)],
            grid=(ng * _MARKOV_NG, 1, 1),
            threadgroup=(_MARKOV_NG, 1, 1),
            output_shapes=[(1,), (1,), (1,), (1, k), (1, k)],
            output_dtypes=[mx.int32, mx.float32, mx.float32, state.dtype, state.dtype],
        )
    red = _markov_kernel("markov_reduce", ["pz", "pm", "pv", "ps", "cum_in", "prm"], ["tok", "prob", "cum_out"], _MARKOV_REDUCE_SRC)
    return red(
        inputs=[pz, pm, pv, ps, cum_in, prm],
        template=[("NG", _MARKOV_NG)],
        grid=(_MARKOV_NG, 1, 1),
        threadgroup=(_MARKOV_NG, 1, 1),
        output_shapes=[(1,), (1,), (1,)],
        output_dtypes=[mx.int32, mx.float32, mx.float32],
    )


def _stored(cache, window: Optional[int] = None):
    """The keys and values written to ``cache`` (excludes unwritten padding rows), capped to ``window`` when non-rotated."""
    k, v = cache.keys_and_values()
    if window is not None and k is not None and k.shape[2] > window and not getattr(cache, "rotated", False):
        k, v = k[..., -window:, :], v[..., -window:, :]
    return k, v


def _draft_offset(cache, rows: int):
    return cache.offset


def _draft_mask(cache, k_old_len: int, total_len: int, num_q_heads: int, dtype, window: Optional[int] = None):
    """SDPA mask respecting ``left_padding`` and window-capped non-rotated caches."""
    pad = getattr(cache, "left_padding", None)
    if pad is None or k_old_len == 0:
        return None
    raw_pads = pad.tolist()
    keys = getattr(cache, "keys", None)
    untrimmed_len = keys.shape[2] if keys is not None else k_old_len
    if hasattr(cache, "_offset"):
        untrimmed_len = min(untrimmed_len, int(cache._offset))
    elif hasattr(cache, "_idx"):
        untrimmed_len = min(untrimmed_len, int(cache._idx))
    if window is not None and untrimmed_len > k_old_len and not getattr(cache, "rotated", False):
        trimmed = untrimmed_len - k_old_len
        pads = [max(0, int(p) - trimmed) for p in raw_pads]
    else:
        pads = [max(0, int(p)) for p in raw_pads]
    if not any(p > 0 for p in pads):
        return None
    rinds = mx.arange(k_old_len, dtype=mx.int32)
    valid_old = rinds[None, :] >= mx.array(pads, dtype=mx.int32)[:, None]
    if getattr(cache, "rotated", False):
        valid_old = mx.roll(valid_old, shift=int(cache._idx), axis=-1)
    if total_len > k_old_len:
        valid = mx.concatenate([valid_old, mx.ones((len(pads), total_len - k_old_len), dtype=mx.bool_)], axis=1)
    else:
        valid = valid_old
    return valid[:, None, None, :]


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

    def absorb(self, context: mx.array, cache, *, compact: bool = True) -> None:
        """The context's keys and values into the cache, at the positions of its tokens (a row's own count: the
        cache's offset, one per row in a batch)."""
        if self._kv_ctx is not None:
            kv = _call_packed(context, self._kv_ctx)
            c = self.kv_heads * self.head_dim
            k_raw, v_raw = kv[..., :c], kv[..., c:]
        else:
            k_raw, v_raw = self.k_proj_ctx(context), self.v_proj_ctx(context)
        k = self.k_norm_ctx(self._split(k_raw, self.kv_heads))
        true_off = _draft_offset(cache, context.shape[0])
        cache.update_and_fetch(self.rope(k, true_off), self._split(v_raw, self.kv_heads))
        if not compact or getattr(cache, "want_states", False):
            return
        if (
            self.window is not None
            and isinstance(cache, (RotatingKVCache, BatchRotatingKVCache))
            and cache.keys is not None
            and not getattr(cache, "rotated", False)
            and cache._idx == cache.keys.shape[2]
            and cache.keys.shape[2] > self.window
        ):
            trim_size = cache.keys.shape[2] - self.window
            cache.keys = cache.keys[..., trim_size:, :]
            cache.values = cache.values[..., trim_size:, :]
            cache._idx = self.window
            if isinstance(cache, BatchRotatingKVCache):
                cache.left_padding = cache.left_padding - trim_size

    def __call__(self, x: mx.array, cache) -> mx.array:
        """The block ``x`` over the cache's context and itself; the block's keys and values are not kept."""
        k, v = _stored(cache, window=self.window)
        offset = _draft_offset(cache, x.shape[0])
        if self._qkv is not None:
            qkv = _call_packed(x, self._qkv)
            nq = self.heads * self.head_dim
            nkv = self.kv_heads * self.head_dim
            q_raw, k_raw, v_raw = qkv[..., :nq], qkv[..., nq : nq + nkv], qkv[..., nq + nkv :]
        else:
            q_raw, k_raw, v_raw = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        q = self.rope(self.q_norm(self._split(q_raw, self.heads)), offset)
        k_all = mx.concatenate([k, self.rope(self.k_norm(self._split(k_raw, self.kv_heads)), offset)], axis=2)
        v_all = mx.concatenate([v, self._split(v_raw, self.kv_heads)], axis=2)
        mask = _draft_mask(cache, k.shape[2], k_all.shape[2], self.heads, q.dtype, window=self.window)
        out = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=self.head_dim**-0.5, mask=mask)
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
        for a in range(0, self.unpadded, _FOLD_TILE):
            rows = slice(a, min(a + _FOLD_TILE, self.unpadded))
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
            fold = (*tuple(mx.concatenate(p) for p in zip(*ws)), mx.concatenate(bs))
        else:
            fold = (mx.concatenate(ws), None, None, mx.concatenate(bs))
        mx.eval(*(a for a in fold if a is not None))
        object.__setattr__(self, "_fold", fold)
        alpha = mx.softmax(self.fuse_weight.astype(mx.float32), axis=-1).astype(dtype).astype(mx.float32)
        dflare_w = mx.stack([l.dflare_norm.weight for l in self.layers] + [self.markov_head.dflare_norm.weight], axis=0)
        dflare_eps = mx.array([self.cfg["rms_norm_eps"]], dtype=mx.float32)
        mx.eval(alpha, dflare_w, dflare_eps)
        object.__setattr__(self, "_alpha", alpha)
        object.__setattr__(self, "_dflare_w", dflare_w)
        object.__setattr__(self, "_dflare_eps", dflare_eps)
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
        B, L, ntaps, D = feats.shape
        if mx.metal.is_available() and D % 4 == 0 and feats.dtype in (mx.bfloat16, mx.float16, mx.float32):
            tg = 256 if D >= 1024 else 32
            eps_arr = getattr(self, "_dflare_eps", None)
            if eps_arr is None or float(norm.eps) != float(self.cfg["rms_norm_eps"]):
                eps_arr = _markov_prm(float(norm.eps), 0.0, 0.0)
            r_idx = row % alpha.shape[0]
            kern = _markov_kernel("dflare_mix_norm", ["feats", "alpha", "norm_w", "prm"], ["out"], _DFLARE_MIX_NORM_SRC)
            return kern(
                inputs=[feats, alpha, norm.weight, eps_arr],
                template=[("T", feats.dtype), ("WT", norm.weight.dtype), ("D", D), ("NTAPS", ntaps),
                          ("TG", tg), ("R_OFF", r_idx), ("W_ROW", False)],
                grid=(tg, B * L, 1),
                threadgroup=(tg, 1, 1),
                output_shapes=[(B, L, D)],
                output_dtypes=[feats.dtype],
            )[0]
        mixed = mx.sum(feats.astype(mx.float32) * alpha[row][None, None, :, None], axis=2)
        return norm(mixed).astype(feats.dtype)

    def absorb(self, feats: mx.array, cache: list, *, rewindable: bool = False) -> None:
        """What the target's pass left for its tokens, (rows, tokens, taps, hidden), into the draft caches: after
        every pass of the target, a prompt's chunk or a step, so the caches hold what the target's do."""
        B, L, ntaps, D = feats.shape
        is_rewindable = rewindable or any(getattr(c, "want_states", False) for c in cache)
        compact = not is_rewindable
        alpha, dw = self._alpha, getattr(self, "_dflare_w", None)
        nl = len(self.layers)
        if alpha is not None and dw is not None and mx.metal.is_available() and D % 4 == 0 and feats.dtype in (mx.bfloat16, mx.float16, mx.float32):
            tg = 256 if D >= 1024 else 32
            kern = _markov_kernel("dflare_mix_norm", ["feats", "alpha", "norm_w", "prm"], ["out"], _DFLARE_MIX_NORM_SRC)
            mixed = kern(
                inputs=[feats, alpha, dw, self._dflare_eps],
                template=[("T", feats.dtype), ("WT", dw.dtype), ("D", D), ("NTAPS", ntaps),
                          ("TG", tg), ("R_OFF", 0), ("W_ROW", True)],
                grid=(tg, B * L, nl),
                threadgroup=(tg, 1, 1),
                output_shapes=[(nl, B, L, D)],
                output_dtypes=[feats.dtype],
            )[0]
            for i, (layer, entry) in enumerate(zip(self.layers, cache)):
                layer.self_attn.absorb(mixed[i], entry, compact=compact)
        else:
            for i, (layer, entry) in enumerate(zip(self.layers, cache)):
                layer.self_attn.absorb(self.mix(feats, i, layer.dflare_norm), entry, compact=compact)
        keep_tail = L if is_rewindable else _INK_FEATS_TAIL
        cache[0].ink_feats = feats[:, -keep_tail:] if L > keep_tail else feats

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
