"""Tables (Markdown) and x/y charts (SVG, light and dark) from the runs. Reads rows.json: one entry per (model,
engine), and the scores written by ref_score.py.

    python report.py            # writes ../TABLES.md and ../charts/<model>-<n>[-dark].svg
"""
import glob
import json
import math
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "runs")
OUT = os.path.join(HERE, "..")


def load(name):
    p = os.path.join(RUNS, name)
    return json.load(open(p)) if os.path.exists(p) else None


def wilson(k, n, z=1.96):
    if not n:
        return 0, 0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def gather():
    rows = json.load(open(os.path.join(HERE, "rows.json")))
    for r in rows:
        lab = r["label"]
        sp, ta, fi = load(f"{lab}_speed.json"), load(f"{lab}_task.json"), load(f"{lab}_fid.json")
        r["speed"] = {}
        for x in (sp or {}).get("results", []):
            if x["size"] in r.get("speed_drop", []) or any(f is None for rd in x["rounds"] for f in rd["finish"]):
                continue
            # what the server says it wrote (a thought it does not stream too) over the client's clock, from sending
            # to the end of the stream: the same figure for every engine
            x["rate"] = statistics.median(sum(t or 0 for t in rd["server_tokens"]) / rd["e2e_s"] for rd in x["rounds"])
            r["speed"][x["size"]] = x
        if ta and ta["n"] and not r.get("task_drop"):
            r["task"] = (ta["right"], ta["n"], ta["by_family"],
                         sum(x["finish"] == "length" and not x["answered"] for x in ta["replies"]), ta.get("s"))
        elif ta and ta["n"]:
            r["task_partial"] = (ta["right"], ta["n"])
        if fi and fi["replies"]:
            reps = [x for x in fi["replies"] if x["n"] > 20 and x["t_last"] > x["t_first"]]
            r["fid_n"] = len(fi["replies"])
            if reps:
                r["fid_rate"] = statistics.median((x["n"] - 1) / (x["t_last"] - x["t_first"]) for x in reps)
            else:  # (a server that sends a reply's text in one piece: whole replies over their whole time)
                r["fid_rate"] = sum(x["n"] for x in fi["replies"]) / sum(x["t_end"] - x["t_send"] for x in fi["replies"])
                r["fid_whole"] = True
            r["fid_ttft"] = statistics.median(x["t_first"] - x["t_send"] for x in fi["replies"])
        for f in sorted(glob.glob(os.path.join(RUNS, f"scores_{r['model_key']}_*.json"))):
            for path, v in json.load(open(f))["runs"].items():
                if os.path.basename(path) == f"{lab}_fid.json":
                    r["fid"] = v
        for f in sorted(glob.glob(os.path.join(RUNS, f"selfscores_{r['model_key']}*.json"))):
            for path, v in json.load(open(f))["runs"].items():
                if os.path.basename(path) == f"{lab}_fid.json":
                    r["self"] = v
    return rows


def md(rows):
    out = []
    for key in dict.fromkeys(r["model_key"] for r in rows):
        mine = [r for r in rows if r["model_key"] == key]
        ran = [r for r in mine if not r.get("cannot")]
        out.append(f"## {mine[0]['model']}\n")
        sizes = sorted({s for r in ran for s in r["speed"]})
        has_fid = any(r.get("fid") for r in ran)
        has_self = any(r.get("self") for r in ran)
        head = ["Engine", "Build"]
        head += ["Tokens that are the release's first choice (95% interval)", "Mean log-prob"] if has_fid else []
        head += ["Same build in float32: first choice"] if has_self else []
        head += ["Tasks right, of 120 (95% interval)"]
        head += [f"Tokens/s, {s} request{'s at once' if s > 1 else ''}" for s in sizes]
        head += ["Tokens/s on the fidelity replies (replies)", "First token"]
        out.append("| " + " | ".join(head) + " |")
        out.append("|" + "---|" * len(head))
        for r in ran:
            cells = [r["engine"], r.get("build", "")]
            f = r.get("fid")
            if has_fid:
                cells += [f"**{f['top1']:.1%}** ({f['top1_lo']:.1%} to {f['top1_hi']:.1%})" if f else "", f"{f['mean_logp']:.3f}" if f else ""]
            if has_self:
                s = r.get("self")
                cells += [f"{s['top1']:.1%} ({s['top1_lo']:.1%} to {s['top1_hi']:.1%})" if s else "other weights"]
            t = r.get("task")
            if t:
                lo, hi = wilson(t[0], t[1])
                cells.append(f"**{t[0]}** ({lo:.0%} to {hi:.0%})" + (f"; {t[3]} cut off at 1,024 tokens" if t[3] else ""))
            elif r.get("task_partial"):
                cells.append(f"not finished ({r['task_partial'][0]} of the first {r['task_partial'][1]})")
            else:
                cells.append("not run")
            cells += [f"**{r['speed'][s]['rate']:.1f}**" if s in r["speed"] else "none" for s in sizes]
            cells.append(f"{r['fid_rate']:.1f} ({r['fid_n']}{', end to end' if r.get('fid_whole') else ''})" if r.get("fid_rate") else "")
            cells.append(f"{r['fid_ttft']:.2f} s" if r.get("fid_ttft") is not None else "")
            out.append("| " + " | ".join(cells) + " |")
        out.append("")
        out.append("Engines that could not run it on this Mac:\n")
        for r in mine:
            if r.get("cannot"):
                out.append(f"- **{r['engine']}**: {r['cannot']}.")
        out.append("")
        out.append("How each was run:\n")
        for r in ran:
            out.append(f"- **{r['engine']}**: `{r['config']}`" + (f". Note: {r['note']}." if r.get("note") else "."))
        out.append("")
    return "\n".join(out)


THEMES = {"light": dict(bg="#fcfcfb", ink="#0b0b0b", ink2="#52514e", grid="#e4e3df", locals="#2a78d6", other="#eb6834",
                        ref="#1baf7a"),
          "dark": dict(bg="#1a1a19", ink="#f0efec", ink2="#c3c2b7", grid="#34332f", locals="#3987e5", other="#d95926",
                       ref="#199e70")}


def nice(lo, hi, n=5):
    span = (hi - lo) or 1
    step = 10 ** math.floor(math.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= n:
            step *= m
            break
    first = math.ceil(lo / step - 1e-9) * step
    return [round(first + i * step, 6) for i in range(int((hi - first) / step + 1e-9) + 1)]


def yval(r, kind):
    if kind == "fid" and r.get("fid"):
        f = r["fid"]
        return 100 * f["top1"], 100 * f["top1_lo"], 100 * f["top1_hi"]
    if kind == "task" and r.get("task"):
        lo, hi = wilson(r["task"][0], r["task"][1])
        return 100 * r["task"][0] / r["task"][1], 100 * lo, 100 * hi
    return None


def chart(mine, size, theme, title, kind):
    c = THEMES[theme]
    pts = [(r, yval(r, kind)) for r in mine if yval(r, kind) and size in r["speed"] and r.get("chart", True)]
    if len(pts) < 2:
        return None
    W, H, L, R, T, B = 820, 520, 70, 30, 60, 84
    xs = [r["speed"][size]["rate"] for r, _ in pts]
    ys = [v for _, y in pts for v in y]
    x0, x1 = 0, max(xs) * 1.22
    y0, y1 = min(ys) - (1.5 if kind == "fid" else 3), min(100.0, max(ys) + (1.2 if kind == "fid" else 3))

    def X(v):
        return L + (v - x0) / (x1 - x0) * (W - L - R)

    def Y(v):
        return H - B - (v - y0) / (y1 - y0) * (H - T - B)

    ylab = "tokens that are the release's first choice" if kind == "fid" else "tasks answered right (of 120)"
    sub = ("Up: closer to the model as released. " if kind == "fid" else "Up: more of the 120 checked answers right. ")
    sub += "Right: faster. Bars: 95% interval."
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="-apple-system, '
         f'Helvetica, Arial, sans-serif" role="img" aria-label="{title}">',
         f'<rect width="{W}" height="{H}" fill="{c["bg"]}"/>',
         f'<text x="{L}" y="24" font-size="15" font-weight="600" fill="{c["ink"]}">{title}</text>',
         f'<text x="{L}" y="43" font-size="12" fill="{c["ink2"]}">{sub}</text>']
    for v in nice(y0, y1):
        s.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{c["grid"]}"/>')
        s.append(f'<text x="{L - 8}" y="{Y(v) + 4:.1f}" font-size="11" text-anchor="end" fill="{c["ink2"]}">{v:g}%</text>')
    for v in nice(x0, x1, 7):
        s.append(f'<text x="{X(v):.1f}" y="{H - B + 18}" font-size="11" text-anchor="middle" fill="{c["ink2"]}">{v:g}</text>')
    s.append(f'<line x1="{L}" x2="{W - R}" y1="{H - B}" y2="{H - B}" stroke="{c["ink2"]}"/>')
    s.append(f'<text x="{(L + W - R) / 2}" y="{H - B + 36 - 2}" font-size="12" text-anchor="middle" fill="{c["ink2"]}" dy="0">tokens per '
             f'second, {size} request{"s at once" if size > 1 else ""} (256-token replies, end to end)</text>')
    s.append(f'<text transform="translate(16 {(T + H - B) / 2}) rotate(-90)" font-size="12" text-anchor="middle" '
             f'fill="{c["ink2"]}">{ylab}</text>')
    # marks first, then each label where it covers no mark, no interval bar and no other label
    marks, boxes, labels = [], [], []
    for r, (y, lo, hi) in pts:
        x, yy = X(r["speed"][size]["rate"]), Y(y)
        col = c["locals"] if r["engine"].startswith("Locals") else c["ref"] if r.get("kind") == "control" else c["other"]
        s.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{Y(lo):.1f}" y2="{Y(hi):.1f}" stroke="{col}" stroke-width="2" opacity="0.4"/>')
        marks.append((r, x, yy, col, y))
        boxes.append((x - 9, yy - 9, x + 9, yy + 9))
        boxes.append((x - 3, Y(hi), x + 3, Y(lo)))

    def clash(box):
        return any(box[0] < q[2] and q[0] < box[2] and box[1] < q[3] and q[1] < box[3] for q in boxes)

    for r, x, yy, col, y in sorted(marks, key=lambda m: m[2]):
        text = f'{r.get("short", r["engine"])}: {r["speed"][size]["rate"]:.0f} tok/s, {y:.1f}%'
        w = 5.9 * len(text) + (10 if r["engine"].startswith("Locals") else 0)
        offsets = [0] + [sgn * k * 15 for k in range(1, 14) for sgn in (-1, 1)]
        inside = lambda b: b[0] >= L + 2 and b[2] <= W - R and b[1] >= T - 6 and b[3] <= H - B - 2
        chosen = None
        for dy in offsets:
            for dx in (12, -12):
                x0b = x + dx if dx > 0 else x + dx - w
                box = (x0b, yy + dy - 9, x0b + w, yy + dy + 6)
                if inside(box) and not clash(box):
                    chosen = (dx, dy, box)
                    break
            if chosen:
                break
        if chosen is None:  # (nowhere free: beside the mark, inside the plot)
            dx = 12 if x + 12 + w <= W - R else -12
            x0b = x + dx if dx > 0 else x + dx - w
            chosen = (dx, 0, (x0b, yy - 9, x0b + w, yy + 6))
        dx, dy, box = chosen
        boxes.append(box)
        if dy:  # a leader from the mark to a label that had to move away from it
            s.append(f'<line x1="{x:.1f}" y1="{yy:.1f}" x2="{(box[0] if dx > 0 else box[2]):.1f}" y2="{yy + dy - 3:.1f}" stroke="{c["ink2"]}" stroke-width="0.75" opacity="0.6"/>')
        weight = ' font-weight="600"' if r["engine"].startswith("Locals") else ""
        labels.append(f'<text x="{box[0]:.1f}" y="{yy + dy + 4:.1f}" font-size="12" fill="{c["ink"]}"{weight}>{text}</text>')
    for r, x, yy, col, y in marks:
        s.append(f'<circle cx="{x:.1f}" cy="{yy:.1f}" r="6" fill="{col}" stroke="{c["bg"]}" stroke-width="2">'
                 f'<title>{r["engine"]}: {r["speed"][size]["rate"]:.1f} tokens/s, {y:.1f}%</title></circle>')
    s += labels
    # legend: colour is never the only cue (every mark is named), this says what the three colours group
    lx = L
    for name, col in (("Locals", c["locals"]), ("the same weights on stock MLX", c["ref"]), ("other engines, their own builds", c["other"])):
        s.append(f'<circle cx="{lx + 5}" cy="{H - 18}" r="4.5" fill="{col}"/>')
        s.append(f'<text x="{lx + 14}" y="{H - 14}" font-size="11" fill="{c["ink2"]}">{name}</text>')
        lx += 26 + 6.0 * len(name)
    s.append("</svg>")
    return "\n".join(s)


def main():
    rows = gather()
    open(os.path.join(OUT, "TABLES.md"), "w").write(md(rows))
    os.makedirs(os.path.join(OUT, "charts"), exist_ok=True)
    for key in dict.fromkeys(r["model_key"] for r in rows):
        mine = [r for r in rows if r["model_key"] == key and not r.get("cannot")]
        kind = "fid" if any(r.get("fid") for r in mine) else "task"
        for size in sorted({s for r in mine for s in r["speed"]}):
            for theme in THEMES:
                what = "speed and fidelity" if kind == "fid" else "speed and checked answers"
                svg = chart(mine, size, theme, f"{mine[0]['model']}: {what}, M4 Pro 24 GB", kind)
                if svg:
                    name = f"{key}-{size}" + ("-dark" if theme == "dark" else "") + ".svg"
                    open(os.path.join(OUT, "charts", name), "w").write(svg)
    print(md(rows))


if __name__ == "__main__":
    main()
