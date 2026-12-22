"""(shadow_sim.py) Time of an exact token with a shadow pass, from the requests and guesses shadow_row.py recorded on
the model. One GPU (a layer step of a row costs C ms; half before the router, half after), one read channel (a command
of n experts takes Bb * n, plus A if the channel was idle), a wait of Wt ms whenever the exact pass must tell the CPU
of a router's result (ALL: at every layer, as MLX does; MISS: only at a layer that misses).
The shadow gets the GPU first for HEAD layers, afterwards whenever the exact pass is blocked on a read. Its router at a
layer names 8 experts; those not in memory and not on their way are read (queued). The exact pass reads what is still
missing ahead of the queue. Memory: LRU of CAP experts a layer; everything read enters it. HEAD=-1: no shadow."""
import numpy as np, json, sys
from collections import OrderedDict
OUT = "/Users/you/locals/results/ssd-research"; NL, K = 40, 8; A, Bb = 0.27, 0.32


def token_time(tops, gs, mems, C, Wt, allw, HEAD):
    """tops, gs: (40, 8) true and guessed experts of one token. Returns (ms, reads, wasted)."""
    tg = 0.0; ch = 0.0; arr = [dict() for _ in range(NL)]; reads = 0; wasted = 0
    sj = 0; queue = []                                        # shadow's next layer; queued shadow reads (layer, experts)

    def pump(now):
        """Start queued shadow commands that the channel can begin by `now`."""
        nonlocal ch
        while queue and ch <= now:
            t0, i, ex = queue.pop(0); st = max(ch, t0); ch = st + (A if ch < t0 else 0.0) + Bb * len(ex)
            for e in ex: arr[i][e] = ch

    def shadow_step():
        nonlocal tg, sj, reads
        i = sj; tg += C; sj += 1
        if gs is None: return
        ex = [e for e in gs[i].tolist() if e not in mems[i] and e not in arr[i]]
        if ex:
            for e in ex: arr[i][e] = np.inf
            queue.append((tg - 0.5 * C, i, ex)); reads += len(ex)
    if HEAD >= 0:
        for _ in range(min(HEAD, NL)): shadow_step()
    for i in range(NL):
        tg += 0.5 * C; pump(tg); tr = tops[i].tolist(); mem = mems[i]
        need = [e for e in tr if e not in mem and e not in arr[i]]
        if allw or need: tg += Wt
        pend = [e for e in tr if e in arr[i]]
        if need:                                              # ahead of the queue, after the command in progress
            st = max(ch, tg); ch = st + (A if ch < tg else 0.0) + Bb * len(need); reads += len(need)
            for e in need: arr[i][e] = ch
        ready = max([tg] + [arr[i][e] for e in tr if e in arr[i]])
        while np.isinf(ready):                                # a guessed read still queued: let the channel run
            pump(max(ch, tg)); ready = max([tg] + [arr[i][e] for e in tr if e in arr[i]])
        while HEAD >= 0 and sj < NL and sj > i and tg + C <= ready: shadow_step(); pump(tg)   # the exact pass is blocked: the shadow runs
        if HEAD >= 0 and sj <= i: sj = i + 1
        tg = max(tg, ready) + 0.5 * C
        for e in arr[i]:
            if e not in tr: wasted += 1
            mem[e] = 1
        for e in tr: mem[e] = 1; mem.move_to_end(e)
        while len(mem) > CAPV[0]:
            for e in mem:
                if e not in tr: del mem[e]; break
            else: break
    while queue: pump(max(ch, tg))                             # reads still queued finish after the token (their time is the next token's)
    return tg, reads, wasted


import os; PERFECT = os.environ.get("PERFECT") == "1"; CAPV = [0]; res = {}
for CAP in (26, 51, 77, 102):
    CAPV[0] = CAP; z = np.load(OUT + f"/shadow_cap{CAP}.npz"); names = [str(n) for n in z["names"]]
    for Wt, allw, wn in ((0.23, True, "wait at every layer"), (0.23, False, "wait only at a miss"), (0.0, False, "no waits")):
        row = {}
        for C, cn in ((0.325, "rows apart"), (0.225, "rows in one call")):
            for HEAD in (-1, 0, 4, 12, 40):
                if HEAD == -1 and C != 0.325: continue
                tot = 0.0; rd = 0; ws = 0; nt = 0
                for n in names:
                    top = z["top/" + n]; g = top if PERFECT else z["guess/" + n]; mems = [OrderedDict() for _ in range(NL)]
                    for t in range(len(top)):
                        ms, r, w = token_time(top[t], None if HEAD < 0 else g[t], mems, 0.325 if HEAD < 0 else C, Wt, allw, HEAD)
                        if t >= 16: tot += ms; rd += r; ws += w; nt += 1
                row[f"{cn}|{HEAD}"] = dict(ms=tot / nt, reads=rd / nt, wasted=ws / nt)
        res[f"{CAP}|{wn}"] = row; base = row["rows apart|-1"]["ms"]
        print(f"memory {CAP}, {wn}: no shadow {base:.1f} ms ({1000/base:.1f} tok/s, {row['rows apart|-1']['reads']:.1f} reads) | " +
              " | ".join(f"{k.replace('|', ' head ')}: {v['ms']:.1f} ms x{base/v['ms']:.2f} ({v['reads']:.0f} reads)" for k, v in row.items() if not k.endswith("-1")), flush=True)
json.dump(res, open(OUT + ("/shadow_sim_perfect.json" if PERFECT else "/shadow_sim.json"), "w"), indent=1)
