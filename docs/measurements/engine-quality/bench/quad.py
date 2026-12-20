"""Quadrant charts: speed across, quality up, one logo a point, the plane cut in four at the median engine.

    python quad.py            # writes ../charts/quad-*.svg (and -dark), from the runs and rows.json

Every point is a measured row of this benchmark. The lines that cut the plane are the medians of the engines on
the chart (so "fast" and "high quality" mean: more than the median engine here), and the caption says so.
"""
import base64
import json
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import report  # noqa: E402

LOGOS = os.path.join(HERE, "..", "charts", "logos")
OUT = os.path.join(HERE, "..", "charts")
FONT = "-apple-system, 'SF Pro Display', 'SF Pro Text', 'Helvetica Neue', Helvetica, Arial, sans-serif"
THEMES = {
    "light": dict(bg="#ffffff", ink="#1d1d1f", ink2="#6e6e73", ink3="#a1a1a6", axis="#c7c7cc", cut="#8e8e93",
                  zone=("#f5f5f7", "#eaf3ff", "#f0f0f2", "#f5f5f7"), zink=("#8e8e93", "#0a6cf0", "#8e8e93", "#8e8e93"),
                  tile="#ffffff", edge="#d2d2d7", blue="#0a6cf0", shadow="0.10"),
    "dark": dict(bg="#000000", ink="#f5f5f7", ink2="#a1a1a6", ink3="#6e6e73", axis="#3a3a3c", cut="#636366",
                 zone=("#111113", "#0b1f3a", "#0c0c0e", "#111113"), zink=("#8e8e93", "#4da3ff", "#8e8e93", "#8e8e93"),
                 tile="#ffffff", edge="#3a3a3c", blue="#2997ff", shadow="0.5"),
}
LOGO = {"Locals": "locals_emblem.png", "Stock MLX": "mlx.png", "oMLX": "omlx.svg", "MTPLX": "mtplx.png", "llama.cpp": "llamacpp.png",
        "Magnitude": "magnitude.svg", "Strata": "strata.svg", "TensorFold": "tensorfold.png"}


def logo(name, x, y, s, uid):
    """The logo fitted in the square (x, y, s), as SVG."""
    f = LOGO[name]
    if f.endswith(".png"):
        b = base64.b64encode(open(os.path.join(LOGOS, "png", f), "rb").read()).decode()
        return f'<image x="{x:.1f}" y="{y:.1f}" width="{s}" height="{s}" preserveAspectRatio="xMidYMid meet" href="data:image/png;base64,{b}"/>'
    t = open(os.path.join(LOGOS, "raw", {"strata.svg": "strata_mark.svg"}.get(f, f))).read()
    t = re.sub(r"<\?xml[^>]*\?>", "", t)
    t = re.sub(r"<metadata>.*?</metadata>", "", t, flags=re.S)
    head = re.search(r"<svg[^>]*>", t).group(0)
    vb = re.search(r'viewBox="([^"]+)"', head).group(1)
    body = t[t.index(head) + len(head):t.rindex("</svg>")]
    for i in set(re.findall(r'id="([^"]+)"', body)):  # ids of its own, so that two logos cannot clash
        body = body.replace(f'id="{i}"', f'id="{uid}{i}"').replace(f"url(#{i})", f"url(#{uid}{i})").replace(f'href="#{i}"', f'href="#{uid}{i}"')
    return f'<svg x="{x:.1f}" y="{y:.1f}" width="{s}" height="{s}" viewBox="{vb}" fill="none">{body}</svg>'


def nice(lo, hi, n=5):
    span = (hi - lo) / n
    mag = 10 ** __import__("math").floor(__import__("math").log10(span))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10)), key=lambda s: abs(s - span))
    a = __import__("math").floor(lo / step) * step
    out = []
    while a <= hi + 1e-9:
        if a >= lo - 1e-9:
            out.append(round(a, 6))
        a += step
    return out


def quad(points, title, sub, xlabel, ylabel, caption, theme, xfmt="{:g}", yfmt="{:g}%", xr=None, yr=None, zones=None):
    """points: dicts name, x, y, line (what is written under the name), mine (Locals), side ('r', 'l', 'a', 'b')."""
    c = THEMES[theme]
    W, H, L, R, T, B = 920, 640, 78, 34, 104, 96
    xs, ys = [p["x"] for p in points], [p["y"] for p in points]
    x0, x1 = xr or (0, max(xs) * 1.22)
    pad = (max(ys) - min(ys)) * 0.3 or 1
    y0, y1 = yr or (min(ys) - pad, max(ys) + pad)
    mx, my = statistics.median(xs), statistics.median(ys)

    def X(v):
        return L + (v - x0) / (x1 - x0) * (W - L - R)

    def Y(v):
        return H - B - (v - y0) / (y1 - y0) * (H - T - B)

    zn = zones or ("Slower · higher quality", "Faster · higher quality", "Slower · lower quality", "Faster · lower quality")
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="{FONT}" role="img"><title>{title}</title>',
         f'<defs><filter id="sh" x="-30%" y="-30%" width="160%" height="170%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.5" '
         f'flood-color="#000" flood-opacity="{c["shadow"]}"/></filter><clipPath id="plot"><rect x="{L}" y="{T}" width="{W - L - R}" '
         f'height="{H - T - B}" rx="14"/></clipPath></defs>',
         f'<rect width="{W}" height="{H}" fill="{c["bg"]}"/>',
         f'<text x="{L}" y="44" font-size="25" font-weight="700" letter-spacing="-0.4" fill="{c["ink"]}">{title}</text>',
         f'<text x="{L}" y="70" font-size="14.5" fill="{c["ink2"]}">{sub}</text>']
    # the four zones: top-left, top-right, bottom-left, bottom-right
    cx, cy = X(mx), Y(my)
    s.append(f'<g clip-path="url(#plot)">')
    for k, (xa, ya, wa, ha) in enumerate(((L, T, cx - L, cy - T), (cx, T, W - R - cx, cy - T), (L, cy, cx - L, H - B - cy),
                                         (cx, cy, W - R - cx, H - B - cy))):
        s.append(f'<rect x="{xa:.1f}" y="{ya:.1f}" width="{wa:.1f}" height="{ha:.1f}" fill="{c["zone"][k]}"/>')
    s.append(f'<line x1="{cx:.1f}" y1="{T}" x2="{cx:.1f}" y2="{H - B}" stroke="{c["bg"]}" stroke-width="3"/>'
             f'<line x1="{L}" y1="{cy:.1f}" x2="{W - R}" y2="{cy:.1f}" stroke="{c["bg"]}" stroke-width="3"/></g>')
    for k, (tx, ty, anchor) in enumerate(((L + 16, T + 26, "start"), (W - R - 16, T + 26, "end"), (L + 16, H - B - 16, "start"),
                                          (W - R - 16, H - B - 16, "end"))):
        s.append(f'<text x="{tx}" y="{ty}" font-size="11" font-weight="600" letter-spacing="0.9" text-anchor="{anchor}" '
                 f'fill="{c["zink"][k]}">{zn[k].upper()}</text>')
    # axes: values only, no grid
    for v in nice(x0, x1):
        if x0 <= v <= x1:
            s.append(f'<text x="{X(v):.1f}" y="{H - B + 22}" font-size="12" text-anchor="middle" fill="{c["ink2"]}">{xfmt.format(v)}</text>')
    for v in nice(y0, y1, 4):
        if y0 < v < y1 and not (yfmt.endswith("%") and v > 100):
            s.append(f'<text x="{L - 12}" y="{Y(v) + 4:.1f}" font-size="12" text-anchor="end" fill="{c["ink2"]}">{yfmt.format(v)}</text>')
    s.append(f'<text x="{(L + W - R) / 2:.1f}" y="{H - B + 48}" font-size="13" font-weight="500" text-anchor="middle" fill="{c["ink"]}">{xlabel}  →</text>')
    s.append(f'<text transform="translate(24 {(T + H - B) / 2:.1f}) rotate(-90)" font-size="13" font-weight="500" text-anchor="middle" '
             f'fill="{c["ink"]}">{ylabel}  →</text>')
    s.append(f'<text x="{L}" y="{H - 18}" font-size="11.5" fill="{c["ink3"]}">{caption}</text>')
    # the points: a white tile with the engine's logo, Locals' larger with a blue ring
    for n, p in enumerate(sorted(points, key=lambda p: p.get("mine", False))):
        px, py = X(p["x"]), Y(p["y"])
        t = 70 if p.get("mine") else 40
        ring = (f'stroke="{c["blue"]}" stroke-width="2.5"' if p.get("mine") else f'stroke="{c["edge"]}" stroke-width="1"')
        s.append(f'<rect x="{px - t / 2:.1f}" y="{py - t / 2:.1f}" width="{t}" height="{t}" rx="{min(t * 0.26, 14):.1f}" fill="{c["tile"]}" {ring} filter="url(#sh)"/>')
        inset = t * (0.09 if p.get("mine") else 0.16)
        s.append(logo(p["logo"], px - t / 2 + inset, py - t / 2 + inset, round(t - 2 * inset, 1), f"l{n}"))
        side = p.get("side", "r")
        if side == "auto":  # to the right where the text fits, else to the left
            side = "r" if px + t / 2 + 10 + 6.6 * max(len(p["line"]), len(p["name"]) * 1.2) < W - R - 8 else "l"
        gap = t / 2 + 10
        if side == "r":
            lx, ly, anchor = px + gap, py - 2, "start"
        elif side == "l":
            lx, ly, anchor = px - gap, py - 2, "end"
        elif side == "a":
            lx, ly, anchor = px, py - gap - 16, "middle"
        else:
            lx, ly, anchor = px, py + gap + 10, "middle"
        fill = c["blue"] if p.get("mine") else c["ink"]
        s.append(f'<text x="{lx:.1f}" y="{ly:.1f}" font-size="{15 if p.get("mine") else 13.5}" font-weight="{700 if p.get("mine") else 600}" '
                 f'text-anchor="{anchor}" fill="{fill}">{p["name"]}</text>')
        s.append(f'<text x="{lx:.1f}" y="{ly + 16:.1f}" font-size="12" text-anchor="{anchor}" fill="{c["ink2"]}">{p["line"]}</text>')
    s.append("</svg>")
    return "\n".join(s)


SHORT = [("Locals", "Locals"), ("Stock MLX", "Stock MLX"), ("oMLX", "oMLX"), ("MTPLX", "MTPLX"), ("llama.cpp", "llama.cpp"),
         ("Magnitude", "Magnitude"), ("Strata", "Strata"), ("TensorFold", "TensorFold")]
SKIP = {"qwen4_locals_nodraft", "qwen4_locals", "qwen4_llamacpp", "qwen4_llamacpp_iq3"}  # the updated Locals build only
SIDES = {("qwen4", 1): {"Locals": "l", "Magnitude": "a", "TensorFold": "r", "Strata": "r", "oMLX": "r", "Stock MLX": "b"},
         ("qwen4", 2): {"Locals": "l", "Magnitude": "a", "TensorFold": "r", "Strata": "r", "oMLX": "r", "Stock MLX": "l"},
         ("inkling", 1): {"Locals": "b", "oMLX": "b", "MTPLX": "l", "llama.cpp": "b", "Stock MLX": "r"},
         ("inkling", 2): {"Locals": "l", "MTPLX": "l", "llama.cpp": "r", "Stock MLX": "b"}}
NOTE = {"oMLX": "guard relaxed", "MTPLX": "swap allowed", "Magnitude": "samples", "Stock MLX": "Locals' weights"}


def fidelity_charts():
    rows = [r for r in report.gather() if r["label"] not in SKIP and not r.get("cannot")]
    for key, model in (("qwen4", "Qwen4-35B-A3B"), ("inkling", "Inkling 2 Mini")):
        for size in (1, 2):
            pts = []
            for r in rows:
                if r["model_key"] != key or size not in r["speed"] or not r.get("fid"):
                    continue
                name = next(s for k, s in SHORT if r["engine"].startswith(k))
                x, y = r["speed"][size]["rate"], 100 * r["fid"]["top1"]
                note = f' · {NOTE[name]}' if name in NOTE else ""
                pts.append(dict(name=name, logo=name, x=x, y=y, mine=name == "Locals", side=SIDES[(key, size)].get(name, "r"),
                                line=f"{x:.0f} tok/s · {y:.1f}%{note}"))
            if len(pts) < 3:
                continue
            what = "one request" if size == 1 else "two requests at once"
            for theme in THEMES:
                svg = quad(pts, f"{model}: speed and quality", f"Every engine on its own best build that fits · {what} · MacBook Pro M4 Pro, 24 GB",
                           "Tokens per second, end to end (256-token replies)", "Tokens that are the release's own first choice",
                           "Lines: the median engine on this chart. Quality: 24 prompts at temperature 0, scored by the model as released. "
                           + ("Locals: its build of 17 December." if key == "qwen4" else ""), theme)
                open(os.path.join(OUT, f"quad-{key}-{size}" + ("-dark" if theme == "dark" else "") + ".svg"), "w").write(svg)
                print("wrote", f"quad-{key}-{size}", theme, [(p["name"], round(p["x"], 1), round(p["y"], 1)) for p in pts] if theme == "light" else "")



LONG = {"inkling": ("Inkling 2 Mini", 48, "2,000 to 16,000 tokens", [("Locals", "inkling_locals_long"), ("Stock MLX", "inkling_mlx_long"), ("llama.cpp", "inkling_llamacpp_long")]),
        "qwen4": ("Qwen4-35B-A3B", 36, "1,000 to 3,000 tokens", [("Locals", "qwen4_locals_cal_long"), ("Stock MLX", "qwen4_mlx_cal_long")])}
LSIDE = {"inkling": {"Locals": "l", "Stock MLX": "l", "llama.cpp": "r"}, "qwen4": {"Locals": "l", "Stock MLX": "r"}}


def long_rows(key):
    """Set L for a model: name -> right answers, asked, reading tokens/s, follow-ups a minute, writing tokens/s, largest size finished."""
    model, asked, _span, engines = LONG[key]
    out = []
    for name, lab in engines:
        d = report.load(f"{lab}_long.json")
        if not d or not d["replies"]:
            continue
        reps = d["replies"]
        cold = [r for r in reps if r["k"] == 0]
        warm = [r for r in reps if r["k"] in (1, 2)]
        wr = [r["write_tps"] for r in reps if r["k"] == 3]
        full = [b["size"] for b in d["by_size"] if b["n"] == 12]
        out.append(dict(name=name, right=d["right"], asked=asked, answered=d["n"],
                        read=sum(r["doc_tokens"] for r in cold) / sum(r["first_s"] for r in cold),
                        follow=60 / statistics.median(r["all_s"] for r in warm) if warm else 0.0,
                        write=statistics.median(wr) if wr else 0.0, largest=max(full) if full else 0, stopped=d.get("stopped")))
    return out


def long_charts():
    for key, (model, asked, span, _e) in LONG.items():
        rows = long_rows(key)
        if len(rows) < 2:
            continue
        for kind, xlabel, what in (("read", "Tokens per second while reading a new document", "reading"),
                                   ("follow", "Follow-up questions answered per minute, document already read", "follow-up questions"),
                                   ("write", "Tokens per second while writing a summary of the document", "writing")):
            pts = []
            for r in rows:
                x, y = r[kind], 100 * r["right"] / r["asked"]
                unit = {"read": "tok/s", "follow": "a minute", "write": "tok/s"}[kind]
                tail = "" if r["answered"] == r["asked"] else f" · stopped after {r['largest']:,} tokens" if r["largest"] else " · stopped"
                pts.append(dict(name=r["name"], logo=r["name"], x=x, y=y, mine=r["name"] == "Locals", side="auto",
                                line=f"{x:.0f} {unit} · {r['right']} of {r['asked']} right{tail}"))
            for theme in THEMES:
                svg = quad(pts, f"{model}: long documents, {what}", f"Questions about documents of {span} · one request · MacBook Pro M4 Pro, 24 GB",
                           xlabel, f"Questions answered right, of {asked}",
                           "Lines: the median engine on this chart. A question an engine never reached counts as not answered: runs stop under 5% free memory.",
                           theme, yr=(0, 128), zones=("Slower · more answered", "Faster · more answered", "Slower · fewer answered", "Faster · fewer answered"))
                open(os.path.join(OUT, f"quad-{key}-long-{kind}" + ("-dark" if theme == "dark" else "") + ".svg"), "w").write(svg)
            print("wrote", f"quad-{key}-long-{kind}", [(p["name"], round(p["x"], 1), round(p["y"], 1)) for p in pts])


def task_charts():
    """Set T: tasks right of 120 against speed at one request (engines that finished the set)."""
    rows = [r for r in report.gather() if r["label"] not in SKIP and not r.get("cannot") and r.get("task") and 1 in r["speed"]]
    for key, model in (("qwen4", "Qwen4-35B-A3B"), ("inkling", "Inkling 2 Mini")):
        pts = []
        for r in rows:
            if r["model_key"] != key:
                continue
            name = next(s for k, s in SHORT if r["engine"].startswith(k))
            x, y = r["speed"][1]["rate"], 100 * r["task"][0] / r["task"][1]
            pts.append(dict(name=name, logo=name, x=x, y=y, mine=name == "Locals",
                            side={"Locals": "b", "Magnitude": "l", "Strata": "l", "Stock MLX": "l"}.get(name, "r"),
                            line=f"{x:.0f} tok/s · {r['task'][0]} of {r['task'][1]} right"))
        if len(pts) < 3:
            continue
        for theme in THEMES:
            svg = quad(pts, f"{model}: tasks with a checked answer", "120 short tasks (words, tracing code, reasoning) · MacBook Pro M4 Pro, 24 GB",
                       "Tokens per second, end to end, one request (256-token replies)", "Tasks answered right, of 120",
                       "Lines: the median engine on this chart. Only engines that finished all 120 tasks are shown.", theme,
                       zones=("Slower · more right", "Faster · more right", "Slower · fewer right", "Faster · fewer right"))
            open(os.path.join(OUT, f"quad-{key}-tasks" + ("-dark" if theme == "dark" else "") + ".svg"), "w").write(svg)
        print("wrote", f"quad-{key}-tasks", [(p["name"], round(p["x"], 1), round(p["y"], 1)) for p in pts])


TOOLS = {"qwen4": ("Qwen4-35B-A3B", [("Locals", "qwen4_locals_cal_tools"), ("Stock MLX", "qwen4_mlx_cal_tools")]),
         "inkling": ("Inkling 2 Mini", [("Locals", "inkling_locals_tools"), ("Stock MLX", "inkling_mlx_tools"), ("llama.cpp", "inkling_llamacpp_tools")])}


def tools_charts():
    for key, (model, engines) in TOOLS.items():
        pts = []
        for name, lab in engines:
            d = report.load(f"{lab}_tools.json")
            if not d:
                continue
            x, y = 60 / d["median_s"], 100 * d["right"] / d["n"]
            pts.append(dict(name=name, logo=name, x=x, y=y, mine=name == "Locals", side={"Locals": "b", "Stock MLX": "l"}.get(name, "b"),
                            line=f"{x:.0f} calls a minute · {d['right']} of {d['n']} right"))
        if len(pts) < 2:
            continue
        for theme in THEMES:
            svg = quad(pts, f"{model}: tool calls", "32 requests that need one call of four tools · one request · MacBook Pro M4 Pro, 24 GB",
                       "Tool calls per minute (median time of a call)", "Calls with the right tool and arguments, of 32",
                       "Lines: the median engine on this chart. Every engine made every call right, so this test separates speed only.", theme,
                       yr=(0, 128), zones=("Slower · more right", "Faster · more right", "Slower · fewer right", "Faster · fewer right"))
            open(os.path.join(OUT, f"quad-{key}-tools" + ("-dark" if theme == "dark" else "") + ".svg"), "w").write(svg)
        print("wrote", f"quad-{key}-tools", [(p["name"], round(p["x"], 1), round(p["y"], 1)) for p in pts])


def png(name):
    """charts/NAME.svg -> charts/png/NAME.png at twice the size (Quick Look draws a square, so the chart is padded and cut)."""
    import subprocess
    import tempfile
    src = open(os.path.join(OUT, name + ".svg")).read()
    w, h = (int(x) for x in re.search(r'viewBox="0 0 (\d+) (\d+)"', src).groups())
    bg = re.search(r'<rect width="\d+" height="\d+" fill="(#[0-9a-f]+)"', src).group(1)
    with tempfile.TemporaryDirectory() as d:
        sq = os.path.join(d, name + ".svg")
        inner = src[src.index(">", src.index("<svg")) + 1:src.rindex("</svg>")]
        open(sq, "w").write(f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 {w} {w}" '
                            f'width="{w}" height="{w}" font-family="{FONT}"><rect width="{w}" height="{w}" fill="{bg}"/>'
                            f'<g transform="translate(0 {(w - h) / 2})">{inner}</g></svg>')
        subprocess.run(["qlmanage", "-t", "-s", str(2 * w), "-o", d, sq], capture_output=True)
        os.makedirs(os.path.join(OUT, "png"), exist_ok=True)
        out = os.path.join(OUT, "png", name + ".png")
        subprocess.run(["sips", "-c", str(2 * h), str(2 * w), os.path.join(d, name + ".svg.png"), "--out", out],
                       capture_output=True)
    return out


if __name__ == "__main__":
    fidelity_charts()
    long_charts()
    task_charts()
    tools_charts()
    for f in sorted(os.listdir(OUT)):
        if f.startswith("quad-") and f.endswith(".svg"):
            png(f[:-4])
