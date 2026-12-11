"""One Metal kernel for a Gated DeltaNet decode step of S <= 16 tokens.

Stock mlx-lm runs about fourteen small kernels per linear-attention layer for
one decode token: conv-state concat and slice, depthwise conv, silu, two q/k
RMS norms and scalings, sigmoid(b), the decay g, the recurrence, and the gated
RMS norm of the output. At batch 1 these launches cost more than their
arithmetic. Here one threadgroup owns one (sequence, value head):

  1. conv + silu for the head's q, k and v channels (and write the new conv state)
  2. RMS-normalize q and k (scaled by Dk^-1/2 and Dk^-1 as in mlx-lm)
  3. the delta-rule recurrence, one simdgroup per 4 rows of the head's state
  4. RMS-normalize the head's output and gate it with silu(z)

Rounding to the activation dtype happens at the same points as in mlx-lm, so
results match the stock path up to summation order.
"""

from __future__ import annotations

import mlx.core as mx

_SOURCE = r"""
    const uint lane = thread_position_in_threadgroup.x;
    const uint sgi = thread_position_in_threadgroup.y;
    const uint tid = sgi * 32 + lane;
    const uint n = threadgroup_position_in_grid.z;
    const uint b = n / Hv;
    const uint hv = n % Hv;
    const uint hk = hv / (Hv / Hk);
    constexpr int C = 2 * Hk * Dk + Hv * Dv;
    constexpr int P = HAS_BA ? (C + Hv * Dv) : (C + Hv * Dv + 2 * Hv);
    constexpr int RPS = Dv / NSG;  // state rows per simdgroup
    const device T* prb = proj + size_t(b) * S * P;
    const device T* csb = conv_state + size_t(b) * (KC - 1) * C;

    threadgroup float q_s[Dk];
    threadgroup float k_s[Dk];
    threadgroup float v_s[Dv];
    threadgroup float o_s[Dv];
    threadgroup float gate_s[2];

    // For S > 1 the head's state rows stay in registers across the steps; a
    // single step streams them (load, update, store), which keeps register
    // pressure and occupancy as in a plain decode kernel.
    const uint base = (b * Hv + hv) * Dv;
    float4 st[S > 1 ? RPS : 1];
    if (S > 1) {
        for (int r = 0; r < RPS; r++) {
            st[r] = *((const device float4*)(state_in + (base + sgi * RPS + r) * Dk) + lane);
        }
    }
    const bool qk_owner = (hv % (Hv / Hk)) == 0;
    //HELD// if (held[b] != 0) {  // a row held this step (parked: it reads no token): its state as it was, output 0
    //HELD//     for (uint i = tid; i < 2 * Dk + Dv; i += NSG * 32) {
    //HELD//         if (i < 2 * Dk && !qk_owner) continue;
    //HELD//         const int ch = i < Dk ? hk * Dk + i : (i < 2 * Dk ? Hk * Dk + hk * Dk + (i - Dk) : 2 * Hk * Dk + hv * Dv + (i - 2 * Dk));
    //HELD//         for (int j = 0; j < KC - 1; j++) conv_state_out[b * (KC - 1) * C + j * C + ch] = csb[j * C + ch];
    //HELD//     }
    //HELD//     for (int r = 0; r < RPS; r++) {
    //HELD//         const uint dv = sgi * RPS + r;
    //HELD//         *((device float4*)(state_out + (base + dv) * Dk) + lane) = *((const device float4*)(state_in + (base + dv) * Dk) + lane);
    //HELD//     }
    //HELD//     if (sgi == 0) for (int i = 0; i < 4; i++) y[(b * S) * Hv * Dv + hv * Dv + lane * 4 + i] = static_cast<T>(0.0f);
    //HELD//     return;
    //HELD// }

    for (int t = 0; t < S; t++) {
        const device T* pr = prb + t * P;
        // 1. conv + silu over the window [conv state | inputs 0..t], and the gates.
        if (tid == 0) {
            //BA// const float bb = float(ba[(b * S + t) * (2 * Hv) + hv]), aa = float(ba[(b * S + t) * (2 * Hv) + Hv + hv]);
            //NOBA// const float bb = float(pr[C + Hv * Dv + hv]), aa = float(pr[C + Hv * Dv + Hv + hv]);
            const float beta = float(static_cast<T>(1.0f / (1.0f + metal::exp(-bb))));
            const float x = float(static_cast<T>(aa + float(dt_bias[hv])));
            const float sp = float(static_cast<T>(x > 20.0f ? x : metal::log(1.0f + metal::exp(x))));
            gate_s[0] = metal::exp(-metal::exp(float(A_log[hv])) * sp);
            gate_s[1] = beta;
        }
        for (uint i = tid; i < 2 * Dk + Dv; i += NSG * 32) {
            const int seg = i < Dk ? 0 : (i < 2 * Dk ? 1 : 2);
            int ch;
            switch (seg) {
                case 0: ch = hk * Dk + i; break;
                case 1: ch = Hk * Dk + hk * Dk + (i - Dk); break;
                default: ch = 2 * Hk * Dk + hv * Dv + (i - 2 * Dk); break;
            }
            float acc = 0.0f;
            for (int j = 0; j < KC; j++) {
                const int pos = t + j;  // position in [conv state (KC-1) | inputs (S)]
                const float xin = pos < KC - 1 ? float(csb[pos * C + ch]) : float(prb[(pos - (KC - 1)) * P + ch]);
                acc += float(conv_w[ch * KC + j]) * xin;
            }
            const float cv = float(static_cast<T>(acc));
            const float sv = float(static_cast<T>(cv / (1.0f + metal::exp(-cv))));
            switch (seg) {
                case 0: q_s[i] = sv; break;
                case 1: k_s[i - Dk] = sv; break;
                default: v_s[i - 2 * Dk] = sv; break;
            }
            if (t == S - 1 && (i >= 2 * Dk || qk_owner)) {
                // New conv state: the last KC-1 entries of [conv state | inputs].
                device T* co = conv_state_out + b * (KC - 1) * C + ch;
                for (int j = 0; j < KC - 1; j++) {
                    const int pos = S + j;
                    co[j * C] = pos < KC - 1 ? csb[pos * C + ch] : prb[(pos - (KC - 1)) * P + ch];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. q/k RMS norms: simdgroup 0 for q, 1 for k.
        if (sgi < 2) {
            threadgroup float* src = sgi == 0 ? q_s : k_s;
            const float4 v4 = *((const threadgroup packed_float4*)(src + lane * 4));
            const float ss = simd_sum(dot(v4, v4));
            const float r = metal::rsqrt((ss + 1e-6f) / float(Dk));  // reference l2norm eps on sum(x^2)
            const float sc_t = static_cast<float>(static_cast<T>(sgi == 0 ? (1.0f / float(Dk)) : metal::rsqrt(float(Dk))));
            const float4 nv = float4(float(static_cast<T>(v4.x * r)), float(static_cast<T>(v4.y * r)),
                                     float(static_cast<T>(v4.z * r)), float(static_cast<T>(v4.w * r)));
            *((threadgroup packed_float4*)(src + lane * 4)) = float4(
                float(static_cast<T>(nv.x * sc_t)), float(static_cast<T>(nv.y * sc_t)),
                float(static_cast<T>(nv.z * sc_t)), float(static_cast<T>(nv.w * sc_t)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. recurrence on the register-resident rows.
        {
            const float g = gate_s[0];
            const float beta = gate_s[1];
            const float4 q4 = *((const threadgroup packed_float4*)(q_s + lane * 4));
            const float4 k4 = *((const threadgroup packed_float4*)(k_s + lane * 4));
            for (int r = 0; r < RPS; r++) {
                const uint dv = sgi * RPS + r;
                float4 sr = (S > 1 ? st[r] : *((const device float4*)(state_in + (base + dv) * Dk) + lane)) * g;
                const float kv = simd_sum(dot(sr, k4));
                const float delta = (v_s[dv] - kv) * beta;
                sr += k4 * delta;
                if (S > 1) {
                    st[r] = sr;
                } else {
                    *((device float4*)(state_out + (base + dv) * Dk) + lane) = sr;
                }
                //STATES// *((device float4*)(states_out + ((size_t)t * B * Hv * Dv + base + dv) * Dk) + lane) = sr;
                const float o = simd_sum(dot(sr, q4));
                if (lane == 0) {
                    o_s[dv] = float(static_cast<T>(o));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. gated RMS norm of the head's output.
        if (sgi == 0) {
            const float4 o4 = *((const threadgroup packed_float4*)(o_s + lane * 4));
            const float ss = simd_sum(dot(o4, o4));
            const float r = metal::rsqrt(ss / float(Dv) + 1e-6f);
            device T* yo = y + size_t(b * S + t) * Hv * Dv + hv * Dv;
            const device T* zp = pr + C + hv * Dv;
            for (int i = 0; i < 4; i++) {
                const int d = lane * 4 + i;
                const float xn = float(static_cast<T>(o4[i] * r * float(norm_w[d])));
                const float z = float(zp[d]);
                yo[d] = static_cast<T>(((SG ? 1.0f : z) / (1.0f + metal::exp(-z))) * xn);  // (SG: Qwen4's gate, a sigmoid)
            }
        }
        if (t + 1 < S) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (S > 1) {
        for (int r = 0; r < RPS; r++) {
            *((device float4*)(state_out + (base + sgi * RPS + r) * Dk) + lane) = st[r];
        }
    }
"""

_KERNEL = {}


def _kernel(states: bool = False, held: bool = False, has_ba: bool = False):
    key = (states, held, has_ba)
    k = _KERNEL.get(key)
    if k is None:
        # the states variant also writes the state after every token (for
        # rewinding a partially accepted draft); the line is absent from the plain one.
        # The held variant takes a flag a row: a row held keeps its state (a parked row, hybrid_batch).
        src = _SOURCE.replace("//STATES//", "" if states else "//")
        tag_on, tag_off = ("//BA// ", "//NOBA//") if has_ba else ("//NOBA// ", "//BA//")
        lines = [line.replace(tag_on, "") for line in src.split("\n") if tag_off not in line]
        src = ("\n".join(line.replace("//HELD// ", "") for line in lines) if held
               else "\n".join(line for line in lines if "//HELD//" not in line))
        in_names = ["proj"] + (["ba"] if has_ba else []) + ["conv_state", "conv_w", "A_log", "dt_bias", "state_in", "norm_w"] + (["held"] if held else [])
        k = _KERNEL[key] = mx.fast.metal_kernel(
            name="locals_gdn_step2" + ("_ba" if has_ba else "") + ("_states" if states else "") + ("_held" if held else ""),
            input_names=in_names,
            output_names=["y", "conv_state_out", "state_out"] + (["states_out"] if states else []),
            source=src,
        )
    return k


def supported(Hk: int, Hv: int, Dk: int, Dv: int, KC: int) -> bool:
    return Dk == 128 and Dv == 128 and Hv % Hk == 0 and KC >= 2


MAX_S = 16


def gdn_decode(proj, conv_state, conv_w, A_log, dt_bias, state, norm_w, Hk, Hv, Dk, Dv, NSG=16, states: bool = False, held=None,
               sigmoid_gate: bool = False, ba=None):
    """proj (B, S, P) -> y (B, S, Hv*Dv), new conv state, new recurrent state
    [, the recurrent state after each token, (S, B, Hv, Dv, Dk)]. ``ba`` (B, S, 2*Hv) optional separate beta/alpha
    projection (eliminating Qwen4's per-layer concatenate). ``held`` (B,) int32, a single token's step only."""
    B, S = proj.shape[0], proj.shape[1]
    KC = conv_w.shape[1]
    C = conv_state.shape[-1]
    shapes = [(B, S, Hv * Dv), (B, KC - 1, C), state.shape]
    dtypes = [proj.dtype, conv_state.dtype, state.dtype]
    if states:
        shapes.append((S,) + tuple(state.shape))
        dtypes.append(state.dtype)
    assert held is None or (S == 1 and not states)
    has_ba = ba is not None
    inputs = ([proj, ba] if has_ba else [proj]) + [conv_state, conv_w, A_log, dt_bias, state, norm_w] + ([held] if held is not None else [])
    outs = _kernel(states, held is not None, has_ba)(
        inputs=inputs,
        template=[("T", proj.dtype), ("Hk", Hk), ("Hv", Hv), ("Dk", Dk), ("Dv", Dv), ("KC", KC), ("NSG", NSG), ("S", S),
                  ("B", B), ("SG", bool(sigmoid_gate)), ("HAS_BA", has_ba)],
        grid=(32, NSG, B * Hv),
        threadgroup=(32, NSG, 1),
        output_shapes=shapes,
        output_dtypes=dtypes,
    )
    return tuple(outs)
