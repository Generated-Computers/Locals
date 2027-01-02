"""Locals's fast paths for Qwen4-35B-A3B (locals/models/qwen4_moe.py), put in place by fuse.py. Qwen4 only.

- A gated delta layer's four input projections as two products (query, key, value and gate at 4 bits; the two
  small ones at 8, as the build has them) and everything after them for a token's step in Qwen3.5's kernel
  (gdn_kernel.py), whose output gate is a sigmoid here.
- A hyper-connection (what a sublayer reads of the four streams and how its output goes back into them; 80 of them
  a token) in kernels where the module makes about thirty MLX operations: the streams normed each on its own
  (``_NORM``, which also makes the add before it), the low-rank gate's two 8-bit products with its SiLU between
  and the gated mean (a few rows: ``_DOWN`` and ``_UPMIX``; a prompt: MLX's products, ``_ACT`` and ``_MIX``), and
  the output added to each stream by its weight (``_PUT``).
- The experts of up to 16 rows (a token's step, a draft's check): the router and the shared expert's gate one 8-bit
  product, the choice in one kernel (``_ROUTE``: the 8 largest logits, their softmax, the slots in expert order),
  the routed experts in moe.py's kernels with gate and up as one projection, and their weighted sum, the gated
  shared expert and the add into the streams in one kernel (``_FEED``). A prompt keeps the module's routing and
  SwitchGLU's sorted gather.
- An attention layer's query (and its gate), key and value projections as one product, and for up to 16 rows (a
  step of one text or of several, a draft's check) the queries' and keys' norms and rotary positions in one kernel
  (``_HEADS``, which also hands the indexer its raw key) and the output's gate in another (``_GATE``). A token's
  step past the budget scores the groups and copies out the keys it picks in two more (``_SCORE``, ``_PICK``);
  other passes take the module's own computation of which keys a query sees.

The same experts and weights as the module's, up to the order of float sums and where a sum is rounded (the module
rounds the softmax over all the experts to the activations' 16 bits before it renormalizes the chosen ones; here the
chosen logits' softmax is float32).
"""

from __future__ import annotations

import math
import os

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.cache import ArraysCache, BatchKVCache

from .fuse import FusedGatedDeltaNet, _concat_quantized, _fusable

_HEADER = """
#pragma clang fp reassociate(off)
#define REDUCE2(n, vals, tots) \\
    threadgroup_barrier(mem_flags::mem_threadgroup); \\
    for (int i_ = 0; i_ < (n); i_++) { const float s_ = simd_sum((vals)[i_]); if (lane == 0) buf[i_][sg] = s_; } \\
    threadgroup_barrier(mem_flags::mem_threadgroup); \\
    if (sg == 0) for (int i_ = 0; i_ < (n); i_++) { \\
        const float s_ = simd_sum(lane < NS ? buf[i_][lane] : 0.0f); if (lane == 0) red[i_] = s_; } \\
    threadgroup_barrier(mem_flags::mem_threadgroup); \\
    for (int i_ = 0; i_ < (n); i_++) (tots)[i_] = red[i_];

template <typename T> inline float4 load_f4_(const device T* p);
template <> inline float4 load_f4_<float>(const device float* p) { return *((const device packed_float4*)p); }
template <> inline float4 load_f4_<half>(const device half* p) { return float4(*((const device packed_half4*)p)); }
template <> inline float4 load_f4_<bfloat16_t>(const device bfloat16_t* p) {
    const ushort4 u = ushort4(*((const device packed_ushort4*)p));
    return float4(as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16),
                  as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16));
}
inline float rope_angle_(int p_i, float ch, float cl) {
    const int p_q = p_i / 4096;
    const float p_hi = float(p_q) * 4096.0f, p_lo = float(p_i - p_q * 4096);
    const float phi_h = p_hi * ch, plo_h = metal::fma(p_hi, ch, -phi_h);
    const float phi_l = p_lo * ch, plo_l = metal::fma(p_lo, ch, -phi_l);
    float s = (phi_h - metal::rint(phi_h)) + (phi_l - metal::rint(phi_l));
    s -= metal::rint(s);
    float rem = s + (plo_h + plo_l + metal::fma(p_hi, cl, p_lo * cl));
    rem -= metal::rint(rem);
    return metal::fma(rem, 6.2831854820251465f, rem * -1.7484555314695172e-7f);
}
"""

# Each stream of a row normed on its own: a threadgroup a row, a thread the dimensions TG apart of every stream. With
# PUT, the streams are first the ones given plus a sublayer's output by each stream's weight (``_PUT``), and those are
# written too: the add after a layer's first sublayer and the read before its second in one launch.
_NORM = """
    constexpr int NS = TG / 32, P = D / TG;
    const uint t = thread_position_in_threadgroup.x, row = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    threadgroup float buf[N][NS];
    threadgroup float red[N];
    float part[N], tot[N], val[N * P];
    const device T* x = streams + size_t(row) * N * D;
    for (int s = 0; s < N; s++) {
        part[s] = 0.0f;
        const float w = PUT ? 2.0f / (1.0f + metal::precise::exp(-float(inj[row * N + s]) / float(N))) : 0.0f;
        for (int c = 0; c < P; c++) {
            const int d = int(t) + c * TG;
            float v = float(x[s * D + d]);
            if (PUT) {
                const T nv = T(v + float(y[size_t(row) * D + d]) * w);
                moved[size_t(row) * N * D + s * D + d] = nv;
                v = float(nv);
            }
            val[s * P + c] = v;
            part[s] += v * v;
        }
    }
    REDUCE2(N, part, tot)
    for (int s = 0; s < N; s++) {
        const float r = metal::rsqrt(tot[s] / float(D) + prm[0]);
        for (int c = 0; c < P; c++) {
            const int d = s * D + int(t) + c * TG;
            normed[size_t(row) * N * D + d] = T(val[s * P + c] * r * weight[d]);
        }
    }
"""

# The low-rank gate's first product for M rows, 8-bit weights in groups of 64 (four values a word): a simdgroup an
# output, a lane the groups 32 apart, each word read once for every row (a row a launch of its own read the weights
# again: 0.34 GB a token and a row). The first RANK outputs leave as the SiLU the second product reads (``_ACT``),
# the others (the weights a sublayer's output goes back by, before their sigmoid) as they are.
_DOWN = """
    constexpr int NG = (N * D) / 64;
    const uint lane = thread_index_in_simdgroup;
    const uint j = thread_position_in_grid.x / 32;
    float acc[M];
    for (int m = 0; m < M; m++) acc[m] = 0.0f;
    for (uint g = lane; g < NG; g += 32) {
        const device uint32_t* wp = w + (size_t(j) * NG + g) * 16;
        float qs[M], xs[M];
        for (int m = 0; m < M; m++) { qs[m] = 0.0f; xs[m] = 0.0f; }
        for (int k = 0; k < 16; k++) {
            const uint word = wp[k];
            const float w0 = float(word & 0xffu), w1 = float((word >> 8) & 0xffu), w2 = float((word >> 16) & 0xffu), w3 = float(word >> 24);
            for (int m = 0; m < M; m++) {
                const device T* xp = normed + size_t(m) * N * D + g * 64 + 4 * k;
                const float x0 = float(xp[0]), x1 = float(xp[1]), x2 = float(xp[2]), x3 = float(xp[3]);
                qs[m] += w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
                xs[m] += (x0 + x1) + (x2 + x3);
            }
        }
        const float sc = float(scales[size_t(j) * NG + g]), bi = float(biases[size_t(j) * NG + g]);
        for (int m = 0; m < M; m++) acc[m] += sc * qs[m] + bi * xs[m];
    }
    for (int m = 0; m < M; m++) {
        const float low = float(T(simd_sum(acc[m])));
        if (lane == 0) {
            if (j < RANK) {
                const float a = float(T(low / float(N)));
                act[m * RANK + j] = T(a * float(T(1.0f / (1.0f + metal::precise::exp(-a)))));
            } else {
                inj[m * NI + (j - RANK)] = T(low);
            }
        }
    }
"""

# The gate's second product and the gated mean (``_MIX``) for M rows: a simdgroup a dimension, its lanes split among
# the streams, a stream's among its row's groups of 64 inputs (8-bit), a group's among its words, each read once for
# every row.
_UPMIX = """
    constexpr int NG = RANK / 64, LPS = 32 / N, LPG = LPS / NG, WPL = 16 / LPG;
    const uint lane = thread_index_in_simdgroup;
    const uint d = thread_position_in_grid.x / 32;
    const uint s = lane / LPS, g = (lane % LPS) / LPG, h = lane % LPG;
    const size_t r = size_t(s) * D + d;
    const device uint32_t* wp = w + (r * NG + g) * 16 + h * WPL;
    float qs[M], xs[M];
    for (int m = 0; m < M; m++) { qs[m] = 0.0f; xs[m] = 0.0f; }
    for (int k = 0; k < WPL; k++) {
        const uint word = wp[k];
        const float w0 = float(word & 0xffu), w1 = float((word >> 8) & 0xffu), w2 = float((word >> 16) & 0xffu), w3 = float(word >> 24);
        for (int m = 0; m < M; m++) {
            const device T* a = act + size_t(m) * RANK + g * 64 + (h * WPL + k) * 4;
            const float x0 = float(a[0]), x1 = float(a[1]), x2 = float(a[2]), x3 = float(a[3]);
            qs[m] += w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
            xs[m] += (x0 + x1) + (x2 + x3);
        }
    }
    const float sc = float(scales[r * NG + g]), bi = float(biases[r * NG + g]);
    for (int m = 0; m < M; m++) {
        const float part = sc * qs[m] + bi * xs[m];
        float sum = 0.0f;
        for (uint t = 0; t < N; t++) {
            const float up = float(T(simd_sum(s == t ? part : 0.0f)));
            sum += float(T(1.0f / (1.0f + metal::precise::exp(-up)))) * float(normed[(size_t(m) * N + t) * D + d]);
        }
        if (lane == 0) out[size_t(m) * D + d] = T(sum / float(N));
    }
"""

# ``_UPMIX`` for a rank whose groups of 64 do not split a stream's lanes evenly (Qwen3.8-Flash-Next's 320: 5 groups,
# 8 lanes): a stream's lanes share its row's words, 16 a group, in runs of WPL, each word by its own group's scale.
_UPMIX_ANY = """
    constexpr int NG = RANK / 64, LPS = 32 / N, WPS = NG * 16, WPL = (WPS + LPS - 1) / LPS;
    const uint lane = thread_index_in_simdgroup;
    const uint d = thread_position_in_grid.x / 32;
    const uint s = lane / LPS, h = lane % LPS;
    const size_t r = size_t(s) * D + d;
    const device uint32_t* wp = w + r * WPS;
    float part[M];
    for (int m = 0; m < M; m++) part[m] = 0.0f;
    for (int k = 0; k < WPL; k++) {
        const uint wi = h * WPL + k;
        if (wi >= WPS) break;
        const uint word = wp[wi];
        const float w0 = float(word & 0xffu), w1 = float((word >> 8) & 0xffu), w2 = float((word >> 16) & 0xffu), w3 = float(word >> 24);
        const float sc = float(scales[r * NG + wi / 16]), bi = float(biases[r * NG + wi / 16]);
        for (int m = 0; m < M; m++) {
            const device T* a = act + size_t(m) * RANK + wi * 4;
            const float x0 = float(a[0]), x1 = float(a[1]), x2 = float(a[2]), x3 = float(a[3]);
            part[m] += sc * (w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3) + bi * ((x0 + x1) + (x2 + x3));
        }
    }
    for (int m = 0; m < M; m++) {
        float sum = 0.0f;
        for (uint t = 0; t < N; t++) {
            const float up = float(T(simd_sum(s == t ? part[m] : 0.0f)));
            sum += float(T(1.0f / (1.0f + metal::precise::exp(-up)))) * float(normed[(size_t(m) * N + t) * D + d]);
        }
        if (lane == 0) out[size_t(m) * D + d] = T(sum / float(N));
    }
"""

COMPILE = os.environ.get("LOCALS_QWEN4_COMPILE", "1") != "0"  # FusedLayer._replayed
# FusedMoe.into: the shared expert as a slot of the experts' kernels. Off unless asked for: 240 fewer operations a step
# (1,845 for 2,085), which was 0.5 ms of a step with almost no work a layer, nothing with a third of Qwen3.8-Flash-Next's,
# and 0.2 ms more with all of it (an M4 Pro: the slot's arithmetic for the two products').
SHARED_SLOT = os.environ.get("LOCALS_QWEN4_SHARED_SLOT", "0") == "1"
# A prompt's pass was handed to the GPU a layer at a time and never waited for, and each layer's cache was left for
# the pass's end: 1.4 to 1.7 GB over the weights for 1,024 tokens (measured on an M4 Pro, by the context before
# them), where a 24 GB Mac has 2.5 GB left beside this model, so a 4,000-token document took it to 3% free.
# A pass of READ_ROWS rows or more now evaluates each layer's cache with the layer (``_held``: 1.0 GB), and where the
# weights leave little room (``read_waits``) it waits for each half of a layer too: 0.36 to 0.7 GB, for 4.5% of
# the reading speed (619 tokens a second against 648). The same operations either way, so the same numbers.
# LOCALS_QWEN4_READ_WAIT=1 or 0 says whether to wait.
READ_ROWS = 128
READ_WAIT = os.environ.get("LOCALS_QWEN4_READ_WAIT") == "1"
FEW_ROWS = 16  # rows whose low-rank gate is ``_DOWN`` and ``_UPMIX`` (more, a prompt: MLX's products, read once for all rows)

_ACT = """
    const uint i = thread_position_in_grid.x;
    const float a = float(T(float(low[i]) / float(N)));
    out[i] = T(a * float(T(1.0f / (1.0f + metal::precise::exp(-a)))));
"""

_MIX = """
    const uint d = thread_position_in_grid.x, row = thread_position_in_grid.y;
    float sum = 0.0f;
    for (int s = 0; s < N; s++) {
        const size_t at = (size_t(row) * N + s) * D + d;
        sum += float(T(1.0f / (1.0f + metal::precise::exp(-float(up[at]))))) * float(normed[at]);
    }
    out[size_t(row) * D + d] = T(sum / float(N));
"""

_PUT = """
    const uint i = thread_position_in_grid.x, row = thread_position_in_grid.y;
    const uint s = i / D, d = i % D;
    const float w = 2.0f / (1.0f + metal::precise::exp(-float(inj[row * N + s]) / float(N)));
    out[size_t(row) * N * D + i] = T(float(streams[size_t(row) * N * D + i]) + float(y[size_t(row) * D + d]) * w);
"""

# The routing of up to 32 rows in one threadgroup, a simdgroup a row (lane i holds experts i, i + 32, ...): the K
# largest logits by K rounds of a simdgroup argmax (ties to the lower index), the weights the softmax of those K (the
# top K of the softmax over all, renormalized), the shared expert's gate (a row's last logit), then the slots in
# expert order (within an expert, by slot) for the expert kernels.
_ROUTE = """
    constexpr int PER = E / 32, KK = K + SH, S = NR * KK, W = E + 1;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_position_in_threadgroup.x;
    threadgroup uint pick_e[S];
    threadgroup float pick_p[S];
    threadgroup uint cnt[E + 1], start[E + 1];
    if (sg < NR) {
        float lg[PER];
        uint taken = 0;
        for (int i = 0; i < PER; i++) lg[i] = float(logits[sg * W + lane + 32 * i]);
        for (int k = 0; k < K; k++) {
            float bv = -INFINITY;
            uint bi = E;
            for (int i = 0; i < PER; i++) {
                const uint e = lane + 32 * i;
                if (!(taken & (1u << i)) && (lg[i] > bv || (lg[i] == bv && e < bi))) { bv = lg[i]; bi = e; }
            }
            const float mv = simd_max(bv);
            const uint mi = min(simd_min(bv == mv ? bi : uint(E)), uint(E - 1));
            if (mi % 32 == lane) taken |= 1u << (mi / 32);
            if (lane == 0) { pick_e[sg * KK + k] = mi; pick_p[sg * KK + k] = mv; }
        }
        if (SH && lane == 0) pick_e[sg * KK + K] = E;  // the shared expert: a slot more, after the routed ones
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < NR && lane == 0) {
        const float v0 = pick_p[sg * KK];
        float z = 0.0f;
        for (int k = 0; k < K; k++) z += metal::exp(pick_p[sg * KK + k] - v0);
        for (int k = 0; k < K; k++) {
            inds[sg * KK + k] = pick_e[sg * KK + k];
            weights[sg * KK + k] = metal::exp(pick_p[sg * KK + k] - v0) / z;
        }
        gate[sg] = 1.0f / (1.0f + metal::precise::exp(-float(logits[sg * W + E])));
        if (SH) { inds[sg * KK + K] = E; weights[sg * KK + K] = gate[sg]; }
    }
    if (tid < E + SH) {
        uint c = 0;
        for (int j = 0; j < S; j++) c += pick_e[j] == tid;
        cnt[tid] = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint c = 0;
        for (int e = 0; e < E + SH; e++) { start[e] = c; c += cnt[e]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < S) {
        const uint e = pick_e[tid];
        uint before = 0;
        for (uint j = 0; j < tid; j++) before += pick_e[j] == e;
        order[start[e] + before] = tid;
    }
"""

# a row's routed experts summed by their weights, plus its gated shared expert, added to each stream by its weight
_FEED = """
    const uint i = thread_position_in_grid.x, row = thread_position_in_grid.y;
    const uint s = i / D, d = i % D;
    constexpr int KK = K + SH;  // (SH: the shared expert's output is the slot after the K routed ones, its weight the gate)
    float acc = 0.0f;
    for (int k = 0; k < K; k++) acc += float(ys[(size_t(row) * KK + k) * D + d]) * weights[row * KK + k];
    const T part = SH ? T(float(T(weights[row * KK + K])) * float(ys[(size_t(row) * KK + K) * D + d]))
                      : T(float(T(gate[row])) * float(shared[size_t(row) * D + d]));
    const T y = T(float(T(acc)) + float(part));
    const float w = 2.0f / (1.0f + metal::precise::exp(-float(inj[row * N + s]) / float(N)));
    out[size_t(row) * N * D + i] = T(float(streams[size_t(row) * N * D + i]) + float(y) * w);
"""

ROUTE_ROWS = 32  # one threadgroup, a simdgroup a row

# A simdgroup a head of a row (the queries' heads, the keys', then the indexer's queries where a row is past its
# budget): its RMS norm, then rotary positions on its first ROT dimensions (halves paired), rounded where the module
# rounds (the normed head, then the rotated one). The first IK threads of a row copy the indexer's raw key out of its
# projection.
_HEADS = """
    constexpr int HALF = ROT / 2, W = QKVW, W0 = (2 * H + 2 * HK) * DH;
    const uint lane = thread_index_in_simdgroup, tx = thread_position_in_grid.x;
    const uint g = tx / 32, row = thread_position_in_grid.y;
    const device T* ik_row = IK_IN_QKV ? (qkv + size_t(row) * W + W0) : (ik + size_t(row) * IW);
    if constexpr (IW > 0) { if (tx < IK) tail[row * IK + tx] = ik_row[(IW - IK) + tx]; }
    const int kind = g < H ? 0 : (g < H + HK ? 1 : 2);
    int dims;
    const device T* x;
    const device float* w;
    device T* dst;
    switch (kind) {
        case 0:
            dims = DH; w = qw;
            x = qkv + size_t(row) * W + g * 2 * DH;
            dst = queries + (size_t(row) * H + g) * DH;
            break;
        case 1:
            dims = DH; w = kw;
            x = qkv + size_t(row) * W + 2 * H * DH + (g - H) * DH;
            dst = keys + (size_t(row) * HK + (g - H)) * DH;
            break;
        default:
            dims = IK; w = iw;
            x = (IW == 0 ? qkv : ik_row) + (g - H - HK) * IK;
            dst = iq + (size_t(row) * IH + (g - H - HK)) * IK;
            break;
    }
    float part = 0.0f;
    for (int d = lane; d < dims; d += 32) { const float v = float(x[d]); part += v * v; }
    const float r = metal::precise::rsqrt(simd_sum(part) / float(dims) + prm[0]);
    const int p_row = pos[row];
    for (int i = lane; i < HALF; i += 32) {
        const int o = i + HALF;
        const float v0 = float(T(float(x[i]) * r * w[i]));
        const float v1 = float(T(float(x[o]) * r * w[o]));
        float cs;
        const float sn = metal::precise::sincos(rope_angle_(p_row, inv[i], inv[HALF + i]), cs);
        dst[i] = T(v0 * cs - v1 * sn);
        dst[o] = T(v1 * cs + v0 * sn);
    }
    for (int d = ROT + int(lane); d < dims; d += 32) {
        dst[d] = T(float(x[d]) * r * w[d]);
    }
"""

# Queries past the budget, a row each. ``meta`` (rows, 4): the groups finished before the query, its text's left
# padding, the query's own column, its text's row in the buffers; ``sizes``: the columns of the attention's key
# buffer and of the indexer's, and the groups scored.
# A simdgroup a group of a row: the sum over the indexer's heads of relu(query . the group's key), the key read where
# the indexer's state keeps it (the group's last column); -inf for a group not finished before the query.
_SCORE = """
    const uint lane = thread_index_in_simdgroup;
    const uint j = thread_position_in_grid.x / 32, row = thread_position_in_grid.y;
    if (j >= uint(sizes[2])) return;
    const int fin = meta[row * 4], pad = meta[row * 4 + 1], text = meta[row * 4 + 3];
    float total = -INFINITY;
    if (int(j) < fin) {
        const device T* key = gvals + (size_t(text) * sizes[1] + pad + j * R + (R - 1)) * IK;
        total = 0.0f;
        if constexpr (IK == 128) {
            const float4 k4 = load_f4_<T>(key + lane * 4);
            for (int h = 0; h < IH; h++)
                total += max(simd_sum(dot(load_f4_<T>(iq + (size_t(row) * IH + h) * 128 + lane * 4), k4)), 0.0f);
        } else {
            for (int h = 0; h < IH; h++) {
                float acc = 0.0f;
                for (int d = int(lane); d < IK; d += 32) acc += float(iq[(size_t(row) * IH + h) * IK + d]) * float(key[d]);
                total += max(simd_sum(acc), 0.0f);
            }
        }
        total *= metal::rsqrt(float(IK));
    }
    if (lane == 0) scores[size_t(row) * sizes[2] + j] = total;
"""

# Zero-copy indirect sparse GQA Flash-Decode + fused output gate over the TAKE chosen groups and unfinished tail.
# Reads keys and values directly from cache buffers (eliminating _PICK's 46 MB/tok gather copy) and supports both
# batched 1-token decode and multi-token (1 <= L <= 16) draft verification / forced spans.
_SPARSE_PASS1 = """
    constexpr int DPT = DH / 32;
    constexpr int G_ALL = H / HK;
    constexpr int G_SUB = G_ALL / GH;
    constexpr int N_SEL = TAKE * R + R;
    constexpr int W = QKVW;
    const uint split_id = threadgroup_position_in_grid.x;
    const uint yg = threadgroup_position_in_grid.y;
    const uint row = threadgroup_position_in_grid.z;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint kvh = yg / G_SUB;
    const uint q0 = kvh * G_ALL + (yg % G_SUB) * GH;
    const int fin = meta[row * 4], pad = meta[row * 4 + 1], own = meta[row * 4 + 2], text = meta[row * 4 + 3];
    const float sc = prm[0];

    float qv[GH][DPT], o[GH][DPT], mx_[GH], se[GH];
    for (int g = 0; g < GH; g++) {
        const device T* qp = queries + (size_t(row) * H + q0 + g) * DH + lane * DPT;
        for (int i = 0; i < DPT; i++) { qv[g][i] = float(qp[i]) * sc; o[g][i] = 0.0f; }
        mx_[g] = -INFINITY;
        se[g] = 0.0f;
    }

    for (int n = int(split_id * NSG + sg); n < N_SEL; n += SPLIT * NSG) {
        int col;
        bool ok;
        if (TAKE > 0 && n < TAKE * R) {
            const uint grp = gid[size_t(row) * TAKE + n / R];
            ok = scores[size_t(row) * sizes[2] + grp] > -INFINITY;
            col = pad + int(grp) * R + (n % R);
        } else {
            col = pad + fin * R + (n - TAKE * R);
            ok = col <= own;
        }
        if (!ok) continue;
        const size_t kv_off = ((size_t(text) * HK + kvh) * sizes[0] + col) * DH + lane * DPT;
        float kk[DPT], vv[DPT];
        if constexpr (DPT % 4 == 0) {
            for (int c = 0; c < DPT; c += 4) {
                const float4 k4 = load_f4_<T>(keys + kv_off + c);
                const float4 v4 = load_f4_<T>(values + kv_off + c);
                kk[c] = k4.x; kk[c + 1] = k4.y; kk[c + 2] = k4.z; kk[c + 3] = k4.w;
                vv[c] = v4.x; vv[c + 1] = v4.y; vv[c + 2] = v4.z; vv[c + 3] = v4.w;
            }
        } else {
            for (int i = 0; i < DPT; i++) { kk[i] = float(keys[kv_off + i]); vv[i] = float(values[kv_off + i]); }
        }
        for (int g = 0; g < GH; g++) {
            float dotp = 0.0f;
            for (int i = 0; i < DPT; i++) dotp = fma(qv[g][i], kk[i], dotp);
            const float score = simd_sum(dotp);
            const float m2 = max(mx_[g], score);
            const float corr = mx_[g] == -INFINITY ? 0.0f : metal::precise::exp(mx_[g] - m2);
            const float e = metal::precise::exp(score - m2);
            mx_[g] = m2;
            se[g] = fma(se[g], corr, e);
            for (int i = 0; i < DPT; i++) o[g][i] = fma(o[g][i], corr, e * vv[i]);
        }
    }

    threadgroup float tm[NSG], tl[NSG], to[NSG][DPT][32];
    for (int g = 0; g < GH; g++) {
        if (lane == 0) { tm[sg] = mx_[g]; tl[sg] = se[g]; }
        for (int i = 0; i < DPT; i++) to[sg][i][lane] = o[g][i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sg) == g % NSG) {
            float M = tm[0];
            for (int u = 1; u < NSG; u++) M = max(M, tm[u]);
            float Lsum = 0.0f, O[DPT];
            for (int i = 0; i < DPT; i++) O[i] = 0.0f;
            for (int u = 0; u < NSG; u++) {
                const float w = tm[u] == -INFINITY ? 0.0f : metal::precise::exp(tm[u] - M);
                Lsum += tl[u] * w;
                for (int i = 0; i < DPT; i++) O[i] = fma(to[u][i][lane], w, O[i]);
            }
            const uint qh = q0 + uint(g);
            if constexpr (SPLIT == 1) {
                const float inv = Lsum > 0.0f ? (1.0f / Lsum) : 0.0f;
                for (int i = 0; i < DPT; i++) {
                    const int d = int(lane) * DPT + i;
                    const float att_v = float(T(O[i] * inv));
                    const float gv = float(qkv[size_t(row) * W + qh * 2 * DH + DH + d]);
                    out[(size_t(row) * H + qh) * DH + d] = T(att_v / (1.0f + metal::precise::exp(-gv)));
                }
            } else {
                const size_t part = (size_t(row) * H + qh) * SPLIT + split_id;
                if (lane == 0) { pm[part] = M; pl[part] = Lsum; }
                for (int i = 0; i < DPT; i++) po[part * DH + lane * DPT + i] = O[i];
            }
        }
        if (g + 1 < GH) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_SPARSE_PASS2 = """
    constexpr int DPT = DH / 32;
    constexpr int W = QKVW;
    const uint qh = thread_position_in_grid.x / 32;
    const uint row = thread_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    if (qh >= H) return;
    const size_t base = (size_t(row) * H + qh) * SPLIT;
    const float m_l = lane < SPLIT ? pm[base + lane] : -INFINITY;
    const float l_l = lane < SPLIT ? pl[base + lane] : 0.0f;
    const float M = simd_max(m_l);
    const float w_l = (lane < SPLIT && m_l > -INFINITY) ? metal::precise::exp(m_l - M) : 0.0f;
    const float Lsum = simd_sum(l_l * w_l);
    const float inv = Lsum > 0.0f ? (1.0f / Lsum) : 0.0f;
    for (int i = 0; i < DPT; i++) {
        const int d = int(lane) * DPT + i;
        float acc = 0.0f;
        for (ushort s = 0; s < SPLIT; s++) {
            acc = fma(po[(base + s) * DH + d], simd_broadcast(w_l, s), acc);
        }
        const float att_v = float(T(acc * inv));
        const float gv = float(qkv[size_t(row) * W + qh * 2 * DH + DH + d]);
        out[(size_t(row) * H + qh) * DH + d] = T(att_v / (1.0f + metal::precise::exp(-gv)));
    }
"""

# Fused 1-simdgroup-per-(b, l) indexer group-key pooling + RMSNorm + partial RoPE (replaces 18 MLX ops in _group_values).
_GVALS = """
    constexpr int HALF = ROT / 2;
    const uint lane = thread_index_in_simdgroup;
    const uint b = thread_position_in_grid.y;
    const uint i = thread_position_in_grid.z;
    const int f = first_a[b];
    const int at = f + int(i);
    device T* dst = out + (size_t(b) * L + i) * IK;
    if ((at + 1) % R != 0) {
        for (int d = int(lane); d < IK; d += 32) dst[d] = T(0.0f);
        return;
    }
    const int idx = meta[0], cap = meta[1];
    threadgroup float pooled[IK];
    float part = 0.0f;
    for (int d = int(lane); d < IK; d += 32) {
        float sum = 0.0f;
        for (int j = 0; j < R; j++) {
            const int rel = int(i) - (R - 1) + j;
            if (rel >= 0) {
                sum += float(raw[(size_t(b) * L + rel) * IK + d]);
            } else if (HAS_HIST && idx + rel >= 0) {
                sum += float(hist[(size_t(b) * cap + (idx + rel)) * IK + d]);
            }
        }
        const float pm = float(T(sum / float(R)));
        pooled[d] = pm;
        part += pm * pm;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float r = metal::precise::rsqrt(simd_sum(part) / float(IK) + prm[0]);
    const int pos_g = at - (R - 1);
    for (int ii = int(lane); ii < HALF; ii += 32) {
        const int oo = ii + HALF;
        const float v0 = float(T(pooled[ii] * r * ikw[ii]));
        const float v1 = float(T(pooled[oo] * r * ikw[oo]));
        float cs;
        const float sn = metal::precise::sincos(rope_angle_(pos_g, inv[ii], inv[HALF + ii]), cs);
        dst[ii] = T(v0 * cs - v1 * sn);
        dst[oo] = T(v1 * cs + v0 * sn);
    }
    for (int d = ROT + int(lane); d < IK; d += 32) dst[d] = T(pooled[d] * r * ikw[d]);
"""

# The indexer's key of each group of R tokens that ends in a pass: the mean of the group's raw keys (those before the
# pass are ``prev``'s, R - 1 a row), rounded, its RMS norm, rotary positions at the group's first token; zeros for a
# token that ends no group. Rounded where the module rounds. A thread a number of a token's key: the module's 50
# operations a layer whenever a group ends (every fourth step, every pass of four), one launch here.
_GROUPKEY = """
    constexpr int HALF = ROT / 2;
    const uint d = thread_position_in_grid.x, j = thread_position_in_grid.y;
    const uint b = j / L, l = j % L;
    const int p = pos[j];
    if ((p + 1) % R != 0) { out[j * IK + d] = T(0.0f); return; }
    const uint o = d < ROT ? (d < HALF ? d + HALF : d - HALF) : d;
    float ss = 0.0f, own = 0.0f, other = 0.0f;
    for (uint k = 0; k < IK; k++) {
        float acc = 0.0f;
        for (int t = 0; t < R; t++) {
            const int at = int(l) - (R - 1) + t;
            acc += at >= 0 ? float(raw[(b * L + at) * IK + k]) : float(prev[(b * (R - 1) + (R - 1 + at)) * IK + k]);
        }
        const float m = float(T(acc / float(R)));
        ss += m * m;
        if (k == d) own = m;
        if (k == o) other = m;
    }
    const float r = metal::precise::rsqrt(ss / float(IK) + prm[0]);
    float v = float(T(own * r * w[d]));
    if (d < ROT) {
        const float ov = float(T(other * r * w[o]));
        const int ii = int(d < HALF ? d : d - HALF);
        float cs;
        const float sn = metal::precise::sincos(rope_angle_(p - (R - 1), inv[ii], inv[HALF + ii]), cs);
        v = d < HALF ? v * cs - ov * sn : v * cs + ov * sn;
    }
    out[j * IK + d] = T(v);
"""

_GATE = """
    constexpr int W = QKVW;
    const uint i = thread_position_in_grid.x, row = thread_position_in_grid.y;
    const float g = float(qkv[size_t(row) * W + (i / DH) * 2 * DH + DH + i % DH]);
    out[size_t(row) * H * DH + i] = T(float(att[size_t(row) * H * DH + i]) / (1.0f + metal::precise::exp(-g)));
"""

STEP_ROWS = 16  # tokens of one text the attention kernels take (more: a prompt, the module's own graph)

_K: dict = {}


def _kernel(name, inputs, outputs, source):
    if name not in _K:
        _K[name] = mx.fast.metal_kernel(name="locals_qwen4_" + name, input_names=inputs, output_names=outputs, source=source,
                                        header=_HEADER)
    return _K[name]


def _tg(dims: int) -> int:
    """The threadgroup a row's norm takes: up to 1,024 threads, a count that divides the stream's width."""
    tg = min(1024, dims) // 32 * 32
    while tg > 32 and dims % tg:
        tg -= 32
    return tg


class FusedGatedResidual:
    """qwen4_moe.GatedResidual in kernels (mixed into the module's class by ``fuse_hyper``)."""

    def norm(self, streams, put=None):
        """Each stream of ``streams`` (..., n * D) normed, as rows (M, n * D). With ``put`` (a sublayer's output and
        the weights before their sigmoid that another connection of the layer gave): (those of the streams with the
        output added, the streams with it added)."""
        n, D = self.n, self.dims
        rows = streams.reshape(-1, n * D)
        M, T = rows.shape[0], rows.dtype
        tg, none = self._tg, self._none
        y, inj = (none, none) if put is None else (put[0].reshape(M, D), put[1])
        normed, moved = _kernel("norm", ["streams", "weight", "prm", "y", "inj"], ["normed", "moved"], _NORM)(
            inputs=[rows, self._w, self._eps, y, inj], template=[("T", T), ("N", n), ("D", D), ("TG", tg), ("PUT", put is not None)],
            grid=(tg, M, 1), threadgroup=(tg, 1, 1), output_shapes=[rows.shape, rows.shape if put is not None else (1,)],
            output_dtypes=[T, T])
        return normed if put is None else (normed, moved.reshape(streams.shape))

    def read(self, normed, shape):
        """What the sublayer reads, (*shape, D), of the normed streams, and the weights (before their sigmoid) its
        output goes back by (the mixer: none)."""
        n, D, r = self.n, self.dims, self._rank
        M, T = normed.shape[0], normed.dtype
        down, up = self.down_inj, self.input_mix_weight_up
        ni = down.weight.shape[0] - r
        if M <= FEW_ROWS and self._bytes:
            act, inj = _kernel("down", ["normed", "w", "scales", "biases"], ["act", "inj"], _DOWN)(
                inputs=[normed, down["weight"], down["scales"], down["biases"]],
                template=[("T", T), ("N", n), ("D", D), ("RANK", r), ("NI", max(ni, 1)), ("M", M)], grid=((r + ni) * 32, 1, 1),
                threadgroup=(32, 1, 1), output_shapes=[(M, r), (M, max(ni, 1))], output_dtypes=[T, T])
            x = _kernel(*(("upmix", ["act", "normed", "w", "scales", "biases"], ["out"], _UPMIX) if self._bytes == 1 else
                          ("upmix_any", ["act", "normed", "w", "scales", "biases"], ["out"], _UPMIX_ANY)))(
                inputs=[act, normed, up["weight"], up["scales"], up["biases"]],
                template=[("T", T), ("N", n), ("D", D), ("RANK", r), ("M", M)], grid=(D * 32, 1, 1), threadgroup=(32, 1, 1),
                output_shapes=[(M, D)], output_dtypes=[T])[0]
            return x.reshape(*shape, D), inj if ni else None
        low = down(normed)
        act = _kernel("act", ["low"], ["out"], _ACT)(
            inputs=[mx.contiguous(low[:, :r]) if ni else low], template=[("T", T), ("N", n)],
            grid=(M * r, 1, 1), threadgroup=(min(256, M * r), 1, 1), output_shapes=[(M, r)], output_dtypes=[T])[0]
        x = _kernel("mix", ["up", "normed"], ["out"], _MIX)(
            inputs=[up(act), normed], template=[("T", T), ("N", n), ("D", D)],
            grid=(D, M, 1), threadgroup=(min(256, D), 1, 1), output_shapes=[(M, D)], output_dtypes=[T])[0]
        return x.reshape(*shape, D), mx.contiguous(low[:, r:]) if ni else None  # (``put`` takes them before the sigmoid)

    def __call__(self, streams):
        x, inj = self.read(self.norm(streams), streams.shape[:-1])
        return x if inj is None else (x, inj)

    def put(self, streams, out, weights):
        n, D = self.n, self.dims
        rows = streams.reshape(-1, n * D)
        M, T = rows.shape[0], rows.dtype
        new = _kernel("put", ["streams", "y", "inj"], ["out"], _PUT)(
            inputs=[rows, out.reshape(M, D), weights], template=[("T", T), ("N", n), ("D", D)],
            grid=(n * D, M, 1), threadgroup=(256, 1, 1), output_shapes=[rows.shape], output_dtypes=[T])[0]
        return new.reshape(streams.shape)


def fuse_hyper(g) -> bool:
    parts = [g.input_mix_weight_down] + ([g.block_inject_weight] if "block_inject_weight" in g else [])
    if not (all(isinstance(m, nn.QuantizedLinear) for m in parts + [g.input_mix_weight_up]) and _fusable(parts)
            and mx.metal.is_available()):
        return False
    g._rank = g.input_mix_weight_down.weight.shape[0]
    g.down_inj = _concat_quantized(parts)
    del g.input_mix_weight_down
    if "block_inject_weight" in g:
        del g.block_inject_weight
    g._w = mx.contiguous(g.hc_norm.weight.astype(mx.float32))
    g._eps = mx.array([g.hc_norm.eps], dtype=mx.float32)
    g._tg = _tg(g.dims)
    g._none = mx.zeros((1,), dtype=mx.float32)
    g._bytes = (all(m.bits == 8 and m.group_size == 64 and getattr(m, "mode", "affine") == "affine" and "bias" not in m
                    for m in (g.down_inj, g.input_mix_weight_up)) and g._rank % 64 == 0 and (g.n * g.dims) % 64 == 0
                and 32 % g.n == 0 and (32 // g.n) % (g._rank // 64) == 0 and 16 % (32 // g.n // (g._rank // 64)) == 0)
    if not g._bytes and (all(m.bits == 8 and m.group_size == 64 and getattr(m, "mode", "affine") == "affine" and "bias" not in m
                             for m in (g.down_inj, g.input_mix_weight_up))
                         and g._rank % 64 == 0 and (g.n * g.dims) % 64 == 0 and 32 % g.n == 0):
        g._bytes = 2  # (the kernels with ``_UPMIX_ANY``: a rank of 320, Qwen3.8-Flash-Next's)
    g.__class__ = type("FusedQwen4GatedResidual", (FusedGatedResidual, type(g)), {})
    return True


_CHOSEN: dict = {}
# Kernels that read the 4-bit weights as they are, once for all rows, with every buffer one of MLX's own. Not the
# fragment-shader ones (frag, fragq), the fastest for these shapes: their textures are memory MLX does not count, and
# beside this model's 16 GB of weights 8 rows of them left a 24 GB Mac 5% of its memory.
_KINDS = ("mma", "multi", "small", "v3")


def product(mod, x: mx.array) -> mx.array:
    """``mod(x)`` for a 4-bit projection and 3 to 16 rows (requests written together, a draft's check): the fastest
    of ``_KINDS`` for this shape and this many rows where a tuning on this GPU timed them and one beat MLX's own
    product (kernels.py; MLX's streams the weights once a row up to 5 rows and is slow at 8: the gated delta layers'
    12,288 x 2,048 takes it 211 us against 128 on an M4 Pro). Nothing is tuned here (locals.lm.patch says why): a
    shape with no timings is MLX's product, as with fewer or more rows."""
    K = x.shape[-1]
    M = x.size // K
    if not 3 <= M <= 16 or x.dtype not in (mx.bfloat16, mx.float16) or getattr(mod, "bits", None) != 4:
        return mod(x)
    key = (mod["weight"].shape[0], K, M, x.dtype)
    choice = _CHOSEN.get(key, 0)
    if choice == 0:
        from . import kernels

        name, choice = "%dx%dx%d" % key[:3] + ("" if x.dtype == mx.float16 else "xbfloat16"), None
        try:
            tune = kernels._load_tune()
            times = (tune.get("__times__") or {}).get(name) or {}
            if kernels._tunable(mod) and "mlx" in times and not kernels._is_stale(tune, name):
                best = min((k for k in _KINDS if k in times and tune.get(name + "|" + k)), key=times.get, default=None)
                if best is not None and times[best] < 0.93 * times["mlx"]:
                    choice = tuple(tune[name + "|" + best])
        except Exception:  # noqa: BLE001  # (no tuning to read: MLX's product)
            choice = None
        _CHOSEN[key] = choice
    if choice is None:
        return mod(x)
    from .kernels import _run

    return _run(choice, x.reshape(M, K), mod).reshape(*x.shape[:-1], -1)


class FusedQwen4GatedDeltaNet(FusedGatedDeltaNet):
    def __call__(self, inputs, mask=None, cache=None):
        proj = mx.concatenate([product(self.in_proj_qz, inputs), self.in_proj_ba(inputs)], axis=-1)
        return product(self.out_proj, self._mix(proj, mask, cache))


def fuse_gdn(lin) -> bool:
    wide, small = [lin.in_proj_qkv, lin.in_proj_z], [lin.in_proj_b, lin.in_proj_a]
    if not (all(isinstance(m, nn.QuantizedLinear) for m in wide + small) and _fusable(wide) and _fusable(small)):
        return False
    from .gdn_kernel import supported

    lin.in_proj_qz, lin.in_proj_ba = _concat_quantized(wide), _concat_quantized(small)
    del lin.in_proj_qkv, lin.in_proj_z, lin.in_proj_b, lin.in_proj_a
    w = lin.conv1d.weight
    lin._gdn_ok = (abs(float(lin.norm.eps) - 1e-6) < 1e-12 and w.ndim == 3 and w.shape[-1] == 1
                   and supported(lin.num_k_heads, lin.num_v_heads, lin.head_k_dim, lin.head_v_dim, w.shape[1]))
    lin._conv_w = mx.contiguous(w.reshape(w.shape[0], w.shape[1]))
    lin._sigmoid_gate = type(lin.norm).__name__ == "SigmoidGatedNorm"
    lin.__class__ = type("FusedQwen4GatedDeltaNet", (FusedQwen4GatedDeltaNet, type(lin)), {})
    return True


def _slice_quantized(src: nn.QuantizedLinear, lo: int, hi: int) -> nn.QuantizedLinear:
    """Zero-copy row slice [lo:hi] of an affine nn.QuantizedLinear without duplicating buffers."""
    q = nn.QuantizedLinear.__new__(nn.QuantizedLinear)
    nn.Module.__init__(q)
    q.group_size, q.bits, q.mode = src.group_size, src.bits, getattr(src, "mode", "affine")
    q.weight, q.scales = src["weight"][lo:hi], src["scales"][lo:hi]
    if src.get("biases") is not None:
        q.biases = src["biases"][lo:hi]
    return q


class FusedAttention:
    """qwen4_moe.Attention with one product for its projections and, for a few tokens of one text, kernels around
    the attention itself."""

    def _project(self, x: mx.array) -> tuple:
        p = self.qkv_proj(x)
        nq, nk = 2 * self.num_attention_heads * self.head_dim, self.num_key_value_heads * self.head_dim
        return p[..., :nq], p[..., nq : nq + nk], p[..., nq + nk :]

    def __call__(self, x: mx.array, cache=None, state=None) -> mx.array:
        from .models.qwen4_moe import pads_of, rows_at

        B, L, _ = x.shape
        rows = B * L
        if (rows > STEP_ROWS or cache is None or state is None
                or (B > 1 and L > 1 and (getattr(cache, "_right_padding", None) is not None
                                         or getattr(state, "_right_padding", None) is not None))):
            return super().__call__(x, cache, state)
        ix, H, HK, DH, T = self.indexer, self.num_attention_heads, self.num_key_value_heads, self.head_dim, x.dtype
        first, pads = rows_at(cache, B), pads_of(cache, B)
        r, take = self.ratio, self.budget // self.ratio
        # (steps of 1..16 rows with any query past the budget: indirect sparse Flash-Decode, including B > 1, L > 1)
        picked = any((f + i + 1) // r > take for f in first for i in range(L))
        if B != 1 and L != 1 and not picked:
            return super().__call__(x, cache, state)
        pos = mx.array(first)[:, None] + mx.arange(L)
        w0 = (2 * H + 2 * HK) * DH
        qkv_ik = getattr(self, "_qkv_ik", None)
        use_fused_ik = qkv_ik is not None and (qkv_ik.bits != 4 or rows <= 2)
        p = product(qkv_ik if use_fused_ik else self.qkv_proj, x).reshape(rows, -1)
        qkvw = p.shape[-1]
        if use_fused_ik:
            qk, iw = p, qkvw - w0
        else:
            qk = ix.index_qk_proj(x)
            iw = qk.shape[-1]
        dims = [("T", T), ("H", H), ("HK", HK), ("DH", DH), ("QKVW", qkvw)]
        queries, keys, raw, iq = _kernel("heads", ["qkv", "ik", "qw", "kw", "iw", "inv", "pos", "prm"], ["queries", "keys", "tail", "iq"], _HEADS)(
            inputs=[p, qk.reshape(rows, -1) if not use_fused_ik else p, self._qw, self._kw, self._iw, self._inv, pos.reshape(rows).astype(mx.int32), self._eps],
            template=dims + [("ROT", self.rope_dims), ("IK", ix.dims), ("IW", iw), ("IH", ix.heads), ("IK_IN_QKV", use_fused_ik)],
            grid=((H + HK + (ix.heads if picked else 0)) * 32, rows, 1), threadgroup=(32, 1, 1),
            output_shapes=[(rows, H, DH), (rows, HK, DH), (rows, ix.dims), (rows, ix.heads, ix.dims) if picked else (1,)],
            output_dtypes=[T, T, T, T])
        values = p[:, (2 * H + HK) * DH : w0]
        q_flat = queries
        if L == 1:
            queries, keys, values = queries.reshape(B, H, 1, DH), keys.reshape(B, HK, 1, DH), values.reshape(B, HK, 1, DH)
        else:
            queries, keys, values = (a.reshape(B, L, -1, DH).swapaxes(1, 2) for a in (queries, keys, values))
        keys, values = cache.update_and_fetch(keys, values)
        gvals = self._fast_store(raw.reshape(B, L, -1), state, first)
        if not getattr(state, "_scratch", False):
            mx.async_eval(state.keys, state.values)  # (the indexer's keys: part of what the step computes, not a graph kept)
        if picked:
            meta = [[(f + i + 1) // r, pd, pd + f + i, b] for b, (f, pd) in enumerate(zip(first, pads)) for i in range(L)]
            out = self._picked(q_flat, p, cache, state, iq, meta)
            return product(self.o_proj, out.reshape(B, L, -1))
        qk_att = p[:, w0:].reshape(B, L, -1) if use_fused_ik else qk
        att = self._attend(queries, keys, values, qk_att, pos, gvals, first, pads, (cache, state))
        out = _kernel("gate", ["att", "qkv"], ["out"], _GATE)(
            inputs=[att.reshape(rows, H * DH), p], template=dims, grid=(H * DH, rows, 1), threadgroup=(256, 1, 1),
            output_shapes=[(rows, H * DH)], output_dtypes=[T])[0]
        return product(self.o_proj, out.reshape(B, L, -1))

    def _group_values(self, raw: mx.array, state, first) -> mx.array:
        """The module's, in one kernel (``_GROUPKEY``) where a group ends in the pass."""
        B, L, D = raw.shape
        r = self.ratio
        if L < r and all((f + i + 1) % r for f in first for i in range(L)):
            return mx.zeros_like(raw)  # (no group ends here)
        idx = 0
        if state is not None and state.keys is not None:
            idx = getattr(state, "_idx", None)
            idx = int(state.offset) if idx is None else int(idx)
        if getattr(self, "_ikw", None) is None or 0 < idx < r - 1:
            return super()._group_values(raw, state, first)
        prev = state.keys[:, 0, idx - (r - 1): idx] if idx else mx.zeros((B, r - 1, D), dtype=raw.dtype)
        pos = mx.array([f + i for f in first for i in range(L)], dtype=mx.int32)
        return _kernel("groupkey", ["raw", "prev", "pos", "w", "inv", "prm"], ["out"], _GROUPKEY)(
            inputs=[raw, prev, pos, self._ikw, self._inv, getattr(self, "_ik_eps", self._eps)],
            template=[("T", raw.dtype), ("IK", D), ("L", L), ("R", r), ("ROT", self.rope_dims)], grid=(D, B * L, 1),
            threadgroup=(min(256, D), 1, 1), output_shapes=[(B, L, D)], output_dtypes=[raw.dtype])[0]

    def _plain(self, first, pads, L: int, T: int):
        """The module's; a pass of one text is every key before it and its own tokens' triangle, made of four
        operations where the comparisons of positions took fifteen."""
        if len(first) != 1 or L == 1 or any(pads) or T != first[0] + L:
            return super()._plain(first, pads, L, T)
        tri = mx.tril(mx.ones((L, L), dtype=mx.bool_))
        return (mx.concatenate([mx.ones((L, T - L), dtype=mx.bool_), tri], axis=1) if T > L else tri)[None, None]

    def _picked(self, queries, qkv, cache, state, iq, meta) -> mx.array:
        """Zero-copy indirect sparse GQA Flash-Decode + fused sigmoid gate for ``R`` query rows (1 <= R <= 16) past
        the budget: scores groups in ``_SCORE``, partitions top ``take`` group IDs, and reads ``cache.keys``/``values``
        in-place across split-K threadgroups without materializing gathered KV copies."""
        ix, H, HK, DH, T, R = self.indexer, self.num_attention_heads, self.num_key_value_heads, self.head_dim, queries.dtype, len(meta)
        qkvw = qkv.shape[-1]
        r, take = self.ratio, self.budget // self.ratio
        G, N = max(max(m[0] for m in meta), take), take * r + r
        meta_a = mx.array(meta, dtype=mx.int32)
        sizes = mx.array([cache.keys.shape[2], state.values.shape[2], G], dtype=mx.int32)
        if take > 0:
            scores = _kernel("score", ["iq", "gvals", "meta", "sizes"], ["scores"], _SCORE)(
                inputs=[iq, state.values, meta_a, sizes], template=[("T", T), ("IH", ix.heads), ("IK", ix.dims), ("R", r)],
                grid=(((G + 3) // 4) * 128, R, 1), threadgroup=(128, 1, 1), output_shapes=[(R, G)], output_dtypes=[mx.float32])[0]
            gid = mx.argpartition(-scores, kth=take - 1, axis=-1)[:, :take]
        else:
            scores = mx.zeros((1,), dtype=mx.float32)
            gid = mx.zeros((1,), dtype=mx.uint32)
        g_all = H // HK
        gh = 4 if g_all >= 4 and g_all % 4 == 0 else (2 if g_all >= 2 and g_all % 2 == 0 else 1)
        g_sub = g_all // gh
        nsg = 4
        split = 1 if N <= 64 else (16 if R <= 2 else 8)
        scale_a = getattr(self, "_scale_f32", None)
        if scale_a is None:
            scale_a = self._scale_f32 = mx.array([self.scale], dtype=mx.float32)
        p1_shapes = [(1,), (1,), (1,), (R, H * DH)] if split == 1 else [(R * H * split,), (R * H * split,), (R * H * split * DH,), (1,)]
        pm, pl, po, out = _kernel("sparse_p1",
                                  ["queries", "keys", "values", "gid", "scores", "meta", "sizes", "prm", "qkv"],
                                  ["pm", "pl", "po", "out"], _SPARSE_PASS1)(
            inputs=[queries, cache.keys, cache.values, gid, scores, meta_a, sizes, scale_a, qkv],
            template=[("T", T), ("H", H), ("HK", HK), ("DH", DH), ("QKVW", qkvw), ("R", r), ("TAKE", take), ("GH", gh), ("SPLIT", split), ("NSG", nsg)],
            grid=(split * nsg * 32, HK * g_sub, R), threadgroup=(nsg * 32, 1, 1),
            output_shapes=p1_shapes, output_dtypes=[mx.float32, mx.float32, mx.float32, T])
        if split == 1:
            return out
        tg2 = min(H, 8) * 32
        (out,) = _kernel("sparse_p2", ["pm", "pl", "po", "qkv"], ["out"], _SPARSE_PASS2)(
            inputs=[pm, pl, po, qkv],
            template=[("T", T), ("H", H), ("HK", HK), ("DH", DH), ("QKVW", qkvw), ("SPLIT", split)],
            grid=(((H * 32 + tg2 - 1) // tg2) * tg2, R, 1), threadgroup=(tg2, 1, 1),
            output_shapes=[(R, H * DH)], output_dtypes=[T])
        return out

    def _fast_store(self, raw: mx.array, state, first) -> mx.array:
        if getattr(self, "_ikw", None) is None:
            return super()._store(raw, state, first)
        B, seq_len, D = raw.shape
        r = self.ratio
        if seq_len < r and all((f + i + 1) % r for f in first for i in range(seq_len)):
            vals = mx.zeros((B, 1, seq_len, D), dtype=raw.dtype)
            return state.update_and_fetch(raw[:, None], vals)[1]
        has_buf = state.keys is not None
        idx = (int(state.offset) if getattr(state, "_idx", None) is None else int(state._idx)) if has_buf else 0
        in_place = has_buf and idx + seq_len <= state.keys.shape[2] and getattr(state, "_right_padding", None) is None
        if in_place:
            # Mutate state.keys before _GVALS binds hist so use_count stays 1 (zero Copy-on-Write every 4th token).
            state.keys[..., idx : idx + seq_len, :] = raw[:, None]
        has_hist = has_buf and idx > 0
        hist = state.keys if has_hist else self._eps
        cap = state.keys.shape[2] if (in_place or has_hist) else 1
        vals = _kernel("gvals", ["raw", "hist", "ikw", "inv", "prm", "first_a", "meta"], ["out"], _GVALS)(
            inputs=[raw, hist, self._ikw, self._inv, self._ik_eps, mx.array(first, dtype=mx.int32),
                    mx.array([idx, cap], dtype=mx.int32)],
            template=[("T", raw.dtype), ("IK", D), ("ROT", self.rope_dims), ("R", r), ("L", seq_len), ("HAS_HIST", has_hist)],
            grid=(32, B, seq_len), threadgroup=(32, 1, 1),
            output_shapes=[(B, 1, seq_len, D)], output_dtypes=[raw.dtype])[0]
        if in_place:
            state.values[..., idx : idx + seq_len, :] = vals
            state.offset = state.offset + seq_len
            if getattr(state, "_idx", None) is not None:
                state._idx = idx + seq_len
            return state.keys_and_values()[1]
        return state.update_and_fetch(raw[:, None], vals)[1]


def fuse_attention(attn) -> bool:
    parts = [attn.q_proj, attn.k_proj, attn.v_proj]
    if not (all(isinstance(m, nn.QuantizedLinear) and "bias" not in m for m in parts) and _fusable(parts)):
        return False
    ik_mod = getattr(attn.indexer, "index_qk_proj", None)
    if isinstance(ik_mod, nn.QuantizedLinear) and "bias" not in ik_mod and _fusable(parts + [ik_mod]):
        w0 = sum(m["weight"].shape[0] for m in parts)
        qall = _concat_quantized(parts + [ik_mod])
        mx.eval(qall.parameters())
        attn.qkv_proj = _slice_quantized(qall, 0, w0)
        attn.indexer.index_qk_proj = _slice_quantized(qall, w0, qall["weight"].shape[0])
        object.__setattr__(attn, "_qkv_ik", qall)
    else:
        attn.qkv_proj = _concat_quantized(parts)
    del attn.q_proj, attn.k_proj, attn.v_proj
    kernels = (mx.metal.is_available() and attn.head_dim % 32 == 0 and attn.rope_dims % 2 == 0
               and attn.rope_dims <= attn.head_dim and attn.q_norm.eps == attn.k_norm.eps
               and attn.q_norm.group == attn.head_dim == attn.k_norm.group and attn.indexer.dims <= 32 * attn.num_attention_heads
               and attn.rope_dims <= attn.indexer.dims and attn.indexer.q_layernorm.eps == attn.q_norm.eps)
    if kernels:
        attn._iw = mx.contiguous(attn.indexer.q_layernorm.weight.astype(mx.float32))
        attn._qw = mx.contiguous(attn.q_norm.weight.astype(mx.float32))
        attn._kw = mx.contiguous(attn.k_norm.weight.astype(mx.float32))
        attn._eps = mx.array([attn.q_norm.eps], dtype=mx.float32)
        exps = np.arange(0, attn.rope_dims, 2, dtype=np.float64) / attn.rope_dims
        cyc = (1.0 / (float(attn.theta) ** exps)) / (2.0 * math.pi)
        cyc_hi = cyc.astype(np.float32)
        cyc_lo = (cyc - cyc_hi.astype(np.float64)).astype(np.float32)
        attn._inv = mx.array(np.stack([cyc_hi, cyc_lo], axis=0))  # (2, HALF) float32
        if attn.indexer.k_layernorm.group == attn.indexer.dims:
            attn._ikw = mx.contiguous(attn.indexer.k_layernorm.weight.astype(mx.float32))  # (``_GROUPKEY``, ``_GVALS``)
            attn._ik_eps = mx.array([attn.indexer.k_layernorm.eps], dtype=mx.float32)
            mx.eval(attn._ikw, attn._ik_eps)
        mx.eval(attn._qw, attn._kw, attn._iw, attn._inv)
    attn.__class__ = type("FusedQwen4Attention", (FusedAttention if kernels else FusedProjections, type(attn)), {})
    return True


class FusedProjections:
    _project = FusedAttention._project


def route(logits: mx.array, k: int, shared: bool = False):
    """A block's routing of rows of its fused router's ``logits`` (rows, E + 1): (experts (rows, k), their weights
    (rows, k) float32, the slots in expert order, the shared expert's gate (rows,) float32). ``shared``: a row has a
    slot more, the shared expert's (index E, its weight the gate), last in expert order."""
    R, E = logits.shape[0], logits.shape[1] - 1
    kk = k + int(shared)
    S = R * kk
    inds, weights, order, gate = _kernel("route", ["logits"], ["inds", "weights", "order", "gate"], _ROUTE)(
        inputs=[logits], template=[("E", E), ("K", k), ("NR", R), ("SH", int(shared))], grid=(1024, 1, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(S,), (S,), (S,), (R,)], output_dtypes=[mx.uint32, mx.float32, mx.uint32, mx.float32])
    return inds.reshape(R, kk), weights.reshape(R, kk), order, gate


class FusedMoe:
    """The experts' block (mlx-lm's Qwen3NextSparseMoeBlock) with the router and the shared expert's gate as one
    product and the experts' gate and up as one projection; ``into`` is the block and the add after it in kernels."""

    def __call__(self, x: mx.array) -> mx.array:
        E, k = self.num_experts, self.top_k
        r = self.route_proj(x)
        gates = mx.softmax(r[..., :E], axis=-1, precise=True)
        inds = mx.stop_gradient(mx.argpartition(gates, kth=-k, axis=-1)[..., -k:])
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        y = (self.switch_mlp(x, inds) * scores[..., None]).sum(axis=-2)
        return y + mx.sigmoid(r[..., E:]) * self.shared_expert(x)

    def _shared(self, rows: mx.array) -> mx.array:
        """The shared expert of a few rows (its fused gate and up, then its down projection: ``product``)."""
        se = self.shared_expert
        if not hasattr(se, "gate_up_proj"):
            return se(rows)
        from mlx_lm.models.activations import swiglu

        gu = product(se.gate_up_proj, rows)
        return product(se.down_proj, swiglu(gu[..., : se.hidden], gu[..., se.hidden:]))

    def fits(self, rows: mx.array) -> bool:
        """Whether ``into`` takes ``rows`` (R, D): few rows of a 16-bit dtype, sizes the kernels split evenly."""
        from .moe import experts_fit

        sw, k, E, R = self.switch_mlp, self.top_k, self.num_experts, rows.shape[0]
        return bool(self.norm_topk_prob and R <= ROUTE_ROWS and E % 32 == 0 and E <= 1024 and R * k <= 1024 and k <= E
                    and experts_fit(rows, sw.gate_up_proj, sw.down_proj, wide=True))

    def into(self, x: mx.array, streams: mx.array, inj: mx.array, n: int):
        """``streams`` (..., n * D) with the block's output for ``x`` (..., D) added to each by ``inj`` (rows, n), the
        weights before their sigmoid; None where the kernels do not take these (a prompt, another dtype)."""
        from .moe import experts_down, experts_up

        sw, D, k, E = self.switch_mlp, x.shape[-1], self.top_k, self.num_experts
        rows = x.reshape(-1, D)
        R = rows.shape[0]
        if not self.fits(rows):
            return None
        # (the shared expert as a slot of the routed experts' kernels where it is quantized as they are: fuse_moe)
        se, T = self.shared_expert, rows.dtype
        slot = bool(getattr(self, "_slot", False)) and se.gate_up_proj["scales"].dtype == T and R * (k + 1) <= 1024
        inds, weights, order, gate = route(self.route_proj(rows), k, slot)
        h = experts_up(rows, inds, sw.gate_up_proj, order, extra=se.gate_up_proj if slot else None)
        ys = experts_down(h, inds, weights, sw.down_proj, order=order, raw=True, extra=se.down_proj if slot else None)
        out = _kernel("feed", ["ys", "weights", "gate", "shared", "streams", "inj"], ["out"], _FEED)(
            inputs=[ys, weights, gate, gate if slot else self._shared(rows), streams.reshape(R, n * D), inj],
            template=[("T", T), ("N", n), ("D", D), ("K", k), ("SH", int(slot))], grid=(n * D, R, 1), threadgroup=(256, 1, 1),
            output_shapes=[(R, n * D)], output_dtypes=[T])[0]
        return out.reshape(streams.shape)


def fuse_moe(block) -> bool:
    """A layer's experts in place; False (unchanged) where the router or the experts are not the build's."""
    from .fuse import _fuse_mlp, _swiglu_mlp
    from .moe import fuse_switch_glu

    sw, routers = block.switch_mlp, [block.gate, block.shared_expert_gate]
    if type(block).__name__ != "Qwen3NextSparseMoeBlock" or block.sharding_group is not None:
        return False
    if not all(isinstance(m, nn.QuantizedLinear) and "bias" not in m for m in routers) or not _fusable(routers):
        return False
    if (type(sw).__name__ != "SwitchGLU" or not hasattr(sw.gate_proj, "bits") or sw.gate_proj.bits != sw.up_proj.bits
            or not fuse_switch_glu(sw)):
        return False
    block.route_proj = _concat_quantized(routers)
    del block.gate, block.shared_expert_gate
    se = block.shared_expert
    if isinstance(getattr(se, "gate_proj", None), nn.QuantizedLinear) and _fusable([se.gate_proj, se.up_proj]) and _swiglu_mlp(se):
        _fuse_mlp(se)
        from .moe import shared_fits

        gu = block.switch_mlp.gate_up_proj
        block._slot = (SHARED_SLOT and block.num_experts < 1024 and isinstance(se.down_proj, nn.QuantizedLinear)
                       and shared_fits(gu["scales"], gu, block.switch_mlp.down_proj, se.gate_up_proj, se.down_proj))
    mx.eval(block.parameters())  # a layer at a time: the separate gate and up freed before the next layer's copy
    mx.clear_cache()
    block.__class__ = type("FusedQwen4Moe", (FusedMoe, type(block)), {})
    return True


def _held(cache) -> list:
    """The arrays a layer's cache holds (a gated delta or n-gram layer's two, attention's keys and values): a pass
    that waits evaluates them with the layer. Left for the pass's end, each kept what it was cut from (a gated
    delta layer's last three inputs: the whole pass's, 14 MB a layer for 1,024 tokens, 0.6 GB by the last layer)."""
    if cache is None:
        return []
    own = cache.cache if isinstance(getattr(cache, "cache", None), list) else [getattr(cache, "keys", None), getattr(cache, "values", None)]
    return [a for a in own if isinstance(a, mx.array)]


class FusedLayer:
    """A decoder layer with the add after its first sublayer in the kernel that norms the streams for its second,
    and its experts and the add after them ``FusedMoe.into`` where that takes the rows."""

    def __call__(self, streams: mx.array, tokens: mx.array, cache=None, extra=None) -> mx.array:
        a, m = self.attn_hyper_connection, self.mlp_hyper_connection
        if not (isinstance(a, FusedGatedResidual) and isinstance(m, FusedGatedResidual)):
            return super().__call__(streams, tokens, cache, extra)
        if "ple" in self:
            streams = (streams.astype(mx.float32) + self.ple(streams, tokens, extra).astype(mx.float32)).astype(streams.dtype)
            if READ_WAIT and streams.size // streams.shape[-1] >= READ_ROWS:
                mx.eval(streams, _held(extra))
        if COMPILE and streams.size // streams.shape[-1] <= FEW_ROWS:
            out = self._replayed(streams, cache, extra)
            if out is not None:
                return out
        read = streams.size // streams.shape[-1] >= READ_ROWS  # (a prompt's pass: READ_ROWS)
        x, weights = a(streams)
        y = self.mixed(x, cache, extra)
        if read and READ_WAIT:
            mx.eval(y, _held(cache), _held(extra))
        normed, streams = m.norm(streams, (y, weights))
        x, weights = m.read(normed, streams.shape[:-1])
        out = self.mlp.into(x, streams, weights, m.n)
        out = out if out is not None else m.put(streams, self.mlp(x), weights)
        if read:
            (mx.eval if READ_WAIT else mx.async_eval)(out, _held(cache), _held(extra))
        return out

    def feed(self, streams: mx.array) -> mx.array:
        hc = self.mlp_hyper_connection
        x, weights = hc(streams)
        if isinstance(hc, FusedGatedResidual):
            out = self.mlp.into(x, streams, weights, hc.n)
            if out is not None:
                return out
        return hc.put(streams, self.mlp(x), weights)

    def _replayed(self, streams: mx.array, cache, extra):
        """A few rows' step with the layer's operations replayed by MLX (``mx.compile``), not made again by Python: the
        same kernels on the same weights, so the same numbers. A token's step is some 2,000 operations, and making
        them took Python 5 ms of an M4 Pro, a fifth of Qwen3.8-Flash-Next's step there and, with what MLX takes to
        launch them, most of a step on a Mac whose GPU is three times as fast. A gated delta layer is one function of
        (streams, its two states); an attention layer's attention stays as it is (its caches grow) and the half after
        it is one. None where the kernels do not take the rows (the caller's own path then)."""
        a, m, mlp = self.attn_hyper_connection, self.mlp_hyper_connection, self.mlp
        D, T = a.dims, streams.dtype
        rows = streams.size // streams.shape[-1]
        fns = self.__dict__.get("_fns")
        if fns is None:
            fns = {}
            object.__setattr__(self, "_fns", fns)  # (not a module of the layer's: outside its parameters)
        ok = fns.get((rows, T))
        if ok is None:
            ok = fns[(rows, T)] = bool(a._bytes and m._bytes and mlp.fits(mx.zeros((rows, D), dtype=T)))
        if not ok:
            return None
        if not self.is_linear:
            x, weights = a(streams)
            y = self.mixed(x, cache, extra)
            fn = fns.get("feed")
            if fn is None:

                def feed(streams, y, weights):
                    normed, moved = m.norm(streams, (y, weights))
                    x, inj = m.read(normed, moved.shape[:-1])
                    return mlp.into(x, moved, inj, m.n)

                fn = fns["feed"] = mx.compile(feed)
            return fn(streams, y, weights)
        from .fuse import _GDN_MAX_S, USE_GDN_KERNEL
        from .gdn_kernel import gdn_decode

        lin, S = self.linear_attn, streams.shape[1]
        wants = bool(getattr(cache, "want_states", False)) if cache is not None else False
        if not (USE_GDN_KERNEL and lin._gdn_ok and cache is not None and cache[0] is not None and cache[1] is not None
                and cache.lengths is None and cache.left_padding is None and getattr(cache, "held", None) is None
                and cache[1].dtype == mx.float32 and cache[0].dtype == T and (S <= _GDN_MAX_S or (wants and S <= 16))):
            return None
        want = wants and S > 1
        fn = fns.get(("gdn", want))
        if fn is None:

            def step(streams, conv, state):
                x, weights = a(streams)
                proj = mx.concatenate([product(lin.in_proj_qz, x), lin.in_proj_ba(x)], axis=-1)
                outs = gdn_decode(proj, conv, lin._conv_w, lin.A_log, lin.dt_bias, state, lin.norm.weight, lin.num_k_heads,
                                  lin.num_v_heads, lin.head_k_dim, lin.head_v_dim, states=want, sigmoid_gate=lin._sigmoid_gate)
                normed, moved = m.norm(streams, (product(lin.out_proj, outs[0]), weights))
                x, inj = m.read(normed, moved.shape[:-1])
                out = mlp.into(x, moved, inj, m.n)
                return (out, outs[1], outs[2]) + ((outs[3], proj[..., : lin.conv_dim]) if want else ())

            fn = fns[("gdn", want)] = mx.compile(step)
        outs = fn(streams, cache[0], cache[1])
        if want:  # (what takes a pass back: FusedGatedDeltaNet._mix's)
            cache.token_states = outs[3]
            cache.token_conv = (cache[0], outs[4])
        cache[0], cache[1] = outs[1], outs[2]
        cache.advance(S)
        return outs[0]


def fuse_layer(layer) -> bool:
    """A decoder layer in place; whether its gated delta layer or its attention was fused."""
    lin, done = getattr(layer, "linear_attn", None), False
    if lin is not None and hasattr(lin, "in_proj_qkv"):
        done = fuse_gdn(lin)
    elif lin is None:
        done = fuse_attention(layer.self_attn)
    fuse_hyper(layer.attn_hyper_connection), fuse_hyper(layer.mlp_hyper_connection)
    if fuse_moe(layer.mlp):
        layer.__class__ = type("FusedQwen4Layer", (FusedLayer, type(layer)), {})
    return done


def drafts_ok(lm, cache) -> bool:
    """Whether a pass over ``cache`` may feed tokens that are taken back after it (the engine's rewind): one row with
    nothing padded, whose gated delta layers are the kernel's (it records the state after each token), as are the
    n-gram layer's two tokens and the drafting head's streams."""
    from .fuse import USE_GDN_KERNEL

    lin = [layer.linear_attn for layer in lm.model.layers if layer.is_linear]
    if not USE_GDN_KERNEL or not all(getattr(m, "_gdn_ok", False) for m in lin):
        return False
    for c in cache:
        if isinstance(c, ArraysCache):
            if (c.lengths is not None or c.left_padding is not None or len(c.cache) < 2 or c.cache[1] is None
                    or c.cache[1].dtype != mx.float32 or c.cache[1].shape[0] != 1):
                return False
        elif not isinstance(c, BatchKVCache):
            return False
    return True


# What the engine weighs a draft by, in steps of one token (an M4 Pro, 4-bit and 3-bit build): a token more in a
# pass, and a round of the head's drafting.
DRAFT_TOKEN_COST, DRAFT_MODEL_COST, DRAFT_MIN_P = 0.3, 0.4, 0.6


def bind_draft(model, folder=None, head=None) -> bool:
    """The build's drafting head as ``model``'s draft model (``model.mtp``), its layer fused as the model's are;
    False where the build has none, or with LOCALS_QWEN4_DRAFT=0 (the model then loads and runs as without one)."""
    from .models.qwen4_moe import load_draft

    if head is None:
        folder = folder or getattr(model, "_folder", None)
        if folder is None or os.environ.get("LOCALS_QWEN4_DRAFT", "1") == "0":
            return False
        head = load_draft(model, folder)
        if head is None:
            return False
    fuse_layer(head.layers[0]), fuse_hyper(head.hyper_connection_mixer)
    mx.eval(head.parameters())
    head.bind(model)
    for name, default in (("draft_model_cost", DRAFT_MODEL_COST), ("draft_min_p", DRAFT_MIN_P)):
        object.__setattr__(model, name, float(os.environ.get("LOCALS_QWEN4_" + name.upper(), default)))
    head.min_p = model.draft_min_p
    head.depth = int(os.environ.get("LOCALS_QWEN4_DRAFT_DEPTH", head.depth))
    return True


MEASURED_ON = "applegpu_g16s"  # the GPU the constants above were measured on (an M4 Pro)


def calibrate(model, force: bool = False):
    """On a GPU other than the one this file's constants were measured on, measure them: a few steps and passes of
    made-up tokens on a cache of their own, a second or two when the model loads.

    A step is a fixed cost (Python and MLX making and launching its 2,000 operations: 10 ms on an M4 Pro, where it
    hides behind the GPU's 14 to 26 ms) plus the GPU's work, and a faster GPU or a slower core changes which of the
    two a choice should serve. So: how often the layers are handed to the GPU (every layer, every second or fourth,
    or only where an attention layer does it: each handing over is a call that costs), what a token more in a pass
    costs in steps and what a draft of the head's costs, from which the head's depth and the probability its drafts
    stop at follow (a draft is worth its cost while the head gives it more than that cost: an M4 Pro's 0.3 + 0.2
    gave the 0.6 that was best there). LOCALS_QWEN4_CALIBRATE=0 keeps the constants, 1 measures on any GPU; a value
    the environment sets is kept. Returns what was measured (None where nothing was)."""
    import time

    want = os.environ.get("LOCALS_QWEN4_CALIBRATE", "auto")
    if want == "0" or not mx.metal.is_available():
        return None
    if not force and want != "1" and mx.device_info().get("architecture", "") == MEASURED_ON:
        return None
    body, head = model.model, getattr(model, "mtp", None)
    vocab = body.args.vocab_size
    toks = [(7919 * i + 104729) % max(vocab - 1024, 1) for i in range(400)]
    cache = model.make_cache()
    mx.eval(model(mx.array([toks[:16]]), cache), [c.state for c in cache])
    at = [16]

    def passes(n: int, count: int = 14) -> float:
        times = []
        for _ in range(count):
            x = mx.array([toks[at[0] % 300 : at[0] % 300 + n]])
            at[0] += 1
            t = time.perf_counter()
            mx.eval(mx.argmax(model(x, cache)[0, -1]))
            times.append(time.perf_counter() - t)
            if n > 1:
                model.rewind(cache, n - 1)
        times = sorted(times[3:])
        return times[len(times) // 2]

    found = {"gpu": mx.device_info().get("architecture", "")}
    try:
        steps = {}
        for every in (1, 2, 4, 0):
            body.hand_over = every
            steps[every] = passes(1)
        best = min(steps, key=steps.get)
        body.hand_over = best if steps[best] < 0.97 * steps[1] else 1  # (a layer at a time unless another is clearly faster)
        found.update(hand_over=int(body.hand_over), step_ms={k: round(1e3 * v, 2) for k, v in steps.items()})
        one = steps[int(body.hand_over)]
        model.want_states(cache, True)
        three = passes(3, 10)
        token = max(0.05, min(1.0, (three - one) / 2 / one))
        found.update(pass3_ms=round(1e3 * three, 2), draft_token_cost=round(token, 3))
        if "LOCALS_QWEN4_DRAFT_TOKEN_COST" not in os.environ:
            object.__setattr__(model, "draft_token_cost", token)
        if head is not None:
            tail, times = cache[-head.cache_entries:], []
            depth, floor = head.depth, head.min_p
            head.min_p = 0.0
            for _ in range(10):
                mx.eval(model(mx.array([[toks[at[0] % 300]]]), cache))
                at[0] += 1
                t = time.perf_counter()
                got = head.draft(toks[at[0] % 300], tail, 2)
                got[0].tolist(), got[1].tolist()
                times.append(time.perf_counter() - t)
            head.min_p = floor
            each = sorted(times[2:])[len(times[2:]) // 2] / 2 / one  # a draft of the head's, in steps
            stop = max(0.2, min(0.9, token + each))
            found.update(draft_ms=round(1e3 * each * one, 2), draft_min_p=round(stop, 3))
            if "LOCALS_QWEN4_DRAFT_MODEL_COST" not in os.environ:
                object.__setattr__(model, "draft_model_cost", 2 * each)
            if "LOCALS_QWEN4_DRAFT_MIN_P" not in os.environ:
                object.__setattr__(model, "draft_min_p", stop)
                head.min_p = stop
            if "LOCALS_QWEN4_DRAFT_DEPTH" not in os.environ:
                head.depth = 4 if stop < 0.4 else (3 if stop < 0.5 else depth)
            found["draft_depth"] = head.depth
    except Exception as e:  # noqa: BLE001  # (the constants stay: a model that loads is worth more than a tuned one)
        body.hand_over = 1
        found["error"] = repr(e)
    object.__setattr__(model, "_calibration", found)
    del cache
    mx.clear_cache()
    return found


def read_waits() -> bool:
    """Whether a prompt's pass waits for each half of a layer (READ_WAIT): where the weights in memory leave under
    8 GB of what the GPU may use (the line below which service.memory_plan gives MLX a smaller pool)."""
    env = os.environ.get("LOCALS_QWEN4_READ_WAIT")
    if env in ("0", "1"):
        return env == "1"
    return int(mx.device_info()["max_recommended_working_set_size"]) - mx.get_active_memory() < (8 << 30)


def fuse(model) -> int:
    """Fuse a Qwen4 text model in place. Returns the number of layers changed."""
    global READ_WAIT
    n = sum(fuse_layer(layer) for layer in model.model.layers)
    fuse_hyper(model.model.hyper_connection_mixer)
    model.model.hand_over = True  # (a layer at a time to the GPU: see Body)
    mx.eval(model.parameters())
    READ_WAIT = read_waits()
    # (what a token more in a pass costs, in steps: the engine's prompt-lookup drafts weigh it too)
    object.__setattr__(model, "draft_token_cost", float(os.environ.get("LOCALS_QWEN4_DRAFT_TOKEN_COST", DRAFT_TOKEN_COST)))
    bind_draft(model)
    if getattr(model, "_folder", None) is not None:  # (a build that was loaded, not a model made in a test)
        calibrate(model)
    return n
