"""Build the A1 HTML poster: check its numbers, draw its charts, print it to PDF and PNG.

  uv run --with playwright==1.65.2 --with pypdf python assignments/poster/build_poster_html.py [--copy-to DIR]

Reads raw results only (results/t5894, t7585, t7607, t7766 to t7768, t7799, clip_x_arch, cue_recall_v2). Rewrites the charts
inside poster.html, then writes poster_a1.pdf and poster_a1.png beside it. Stops if a printed number differs from the
raw files, if text overflows or is under the minimum size, or if the PDF is not one 594 x 841 mm page.
"""
import argparse
import json
import re
import shutil
from math import log10, sqrt
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R = ROOT / "results"
W_MM, H_MM = 594, 841
MIN_PT = 44 * W_MM / 900  # template minimum of 44 pt on a 900 mm wide slide, scaled to A1 width
F = 10.3                  # chart text in mm (29.2 pt)
T5, T7 = 2.570582, 2.364624  # t quantiles 0.975, 5 and 7 df
INK, SOFT, RULE, HYPER, SLOTS, BASE = "#211c26", "#5b5462", "#d5d0d9", "#86338f", "#00708c", "#77717d"
TABLES = {"T_clean_rs": "Matched", "T_eval": "Legacy", "T_heldout": "Unseen"}
SHOWN = {"Legacy": "Yang's bots"}  # printed name; the raw results keep "Legacy" in their keys


# ---------- core: numbers ----------
def t_ci(xs):
    """Mean and half width of the 95% t interval over six or eight seeds."""
    return mean(xs), {6: T5, 8: T7}[len(xs)] * stdev(xs) / sqrt(len(xs))


def money(v, plus=True):
    sign = "−" if round(v, 2) < 0 else "+" if plus else ""
    return f"{sign}${abs(v):.2f}"


def span(lo, hi):
    return f"[{lo:.2f}, {hi:.2f}]".replace("-", "−")


def benchmark(levels):
    """{(table, arm): (mean, half)}: gain over Yang (2026) PPO, paired per seed, averaged over both widths."""
    arms = ("oracle", "m2_pool", "slot_pool", "raw_exog_pool", "raw_bneck16_pool")
    return {(name, arm): t_ci([mean(levels[arm, h, s][t] - levels["base_cc", h, s][t] for h in (128, 512))
                               for s in range(301, 309)])
            for t, name in TABLES.items() for arm in arms}


def clip_arch(profit, summary):
    """{(arm or "pooled", table): (mean, half, Holm p)}: clip 0.0125 minus 0.2, paired per seed.

    Means and intervals come from the per-seed profits. They must agree with the study's scored summary, which
    supplies the Holm p values (3 pooled contrasts, 9 arm contrasts).
    """
    arms, seeds, out = ("base_cc", "slot_pool", "m2_pool"), range(501, 507), {}
    diff = lambda arm, t, s: profit[arm, .0125, s][t] - profit[arm, .2, s][t]
    for r in summary["pooled"] + summary["cells"]:
        arm, t = r.get("arch", "pooled"), r["table"]
        m, half = t_ci([mean(diff(a, t, s) for a in (arms if arm == "pooled" else (arm,))) for s in seeds])
        # The scorer rounds its t quantile, so half widths agree to about 0.05%.
        assert abs(m - r["mean"]) < 1e-6 and abs(half - r["half"]) < 1e-3 * half, (arm, t, m, half, r)
        out[arm, TABLES[t]] = m, half, r["p_holm"]
    assert len(out) == 12
    return out


def saturation(final):
    """{(arm, table): [(update, mean, seeds)]} greedy profit at each checkpoint."""
    return {(arm, t): [(u, mean(final["levels"][str(u)][f"{arm}_{t}"]), final["levels"][str(u)][f"{arm}_{t}"])
                       for u in (1000, 3000, 6000)]
            for arm in ("base_cc", "slot_pool", "m2_pool", "oracle") for t in TABLES.values()}


def raw_numbers(d):
    """Every number printed in the running text, by data-n key."""
    clip, con = d["clip"], d["fcp"]["contrasts"]["m2_vs_slot_fcp|Unseen"]
    kls = [a["kl_last"] for a in d["final"]["arms"].values()]
    wm = {k: v["obs"] for k, v in d["wm"]["manipulation"]["rows"].items() if "_shuf_" not in k}
    runs, ca = d["final"]["runs"], d["clip_arch"]
    return {
        "cue.mingru.239": f"{mean(d['cue']['cells']['mingru@239']['acc']):.1f}%",
        "clip.gain": money(clip["primary"]["mean"]),
        "clip.ci": span(clip["primary"]["ci_lo"], clip["primary"]["ci_hi"]),
        "clip.p": f"{clip['p_adj']:.4f}",
        "clip_arch.slots.Matched": money(ca["slot_pool", "Matched"][0]),
        "clip_arch.slots.Matched.p": f"{ca['slot_pool', 'Matched'][2]:.3f}",
        "clip_arch.hyper.Matched": money(ca["m2_pool", "Matched"][0]),
        "clip_arch.yang.Matched": money(ca["base_cc", "Matched"][0]),
        "clip_arch.hyper.Unseen": money(ca["m2_pool", "Unseen"][0]),
        "clip_arch.hyper.Unseen.p": f"{ca['m2_pool', 'Unseen'][2]:.3f}",
        "sat.oracle.Unseen": money(d["sat"]["oracle", "Unseen"][-1][1], plus=False),
        "sat.count": f"{sum(r['saturated_at'] is not None for r in runs.values())} of {len(runs)}",
        "sat.kl": f"{min(kls):.2f}–{max(kls):.2f}",
        "fcp.m2_vs_slot": money(con["mean"]),
        "fcp.m2_vs_slot.ci": span(con["lo"], con["hi"]),
        "gated.legacy": money(-d["gated"]["primary"]["P2"]["mean"], plus=False),
        "wm.pass": f"{sum(v > 0.05 for v in wm.values())} of {len(wm)}",
    }


def mismatches(html, numbers):
    printed = re.findall(r'data-n="([^"]+)">([^<]*)<', html)
    bad = [f"{k}: printed {v!r}, raw {numbers.get(k)!r}" for k, v in printed if numbers.get(k) != v]
    return bad + [f"{k}: never printed" for k in numbers if k not in dict(printed)]


# ---------- core: drawing (units are mm) ----------
def text(x, y, s, fill=INK, anchor="start", bold=False, size=F):
    return (f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"'
            f'{" font-weight=" + chr(34) + "700" + chr(34) if bold else ""}>{s}</text>')


def line(x1, y1, x2, y2, stroke=RULE, w=.4, extra=""):
    return f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{stroke}" stroke-width="{w}" {extra}/>'


def dot(x, y, fill, r=2.6, extra=""):
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{fill}" {extra}/>'


def svg(w, h, parts):
    return f'<svg viewBox="0 0 {w} {h}" role="img">{"".join(parts)}</svg>'


def deck():
    out, w, gap = [], 58, 8.3
    for i, (glyph, n, color) in enumerate((("♠", 12, INK), ("♣", 8, INK), ("♥", 10, "#b3312c"), ("♦", 10, "#b3312c"))):
        x, goal = i * (w + gap), i == 1
        out.append(f'<rect x="{x + .6:.1f}" y="1" width="{w - 1.2}" height="21" rx="2" fill="none" '
                   f'stroke="{HYPER if goal else RULE}" stroke-width="{1.2 if goal else .5}"/>')
        out += [text(x + 19, 17, glyph, color, "middle", size=17), text(x + 38, 15.2, n, anchor="middle", bold=True)]
    out.append(text(w + gap + w / 2, 33, "hidden goal", HYPER, "middle", True))
    out.append(text(257, 33, "one possible deck", SOFT, "end"))
    return svg(257, 35, out)


def interfaces():
    out = [f'<defs><marker id="a" viewBox="0 0 6 6" refX="5.5" refY="3" markerWidth="5" markerHeight="5" orient="auto">'
           f'<path d="M0 0L6 3L0 6z" fill="{SOFT}"/></marker></defs>']
    rows = (("Concatenated", INK, "128 numbers"), ("Compressed", INK, "16 numbers"),
            ("Valuation Slots", SLOTS, "suit values"), ("Belief Hypernet", HYPER, "suit values"))
    for i, (name, color, form) in enumerate(rows):
        y, mid = i * 21 + 1, i * 21 + 9
        out.append(text(0, mid + 3.7, name, color, bold=i > 1))
        for x, w, label, c in ((88, 67, form, color), (168, 38, "Policy", INK), (222, 35, "Action", INK)):
            out += [f'<rect x="{x}" y="{y}" width="{w}" height="16" rx="1.5" fill="none" '
                    f'stroke="{c if c != INK else BASE}" stroke-width="{.9 if c != INK else .5}"/>',
                    text(x + w / 2, mid + 3.7, label, c, "middle")]
        out += [line(155.5, mid, 167.5, mid, SOFT, .7, 'marker-end="url(#a)"'),
                line(206.5, mid, 221.5, mid, SOFT, .7, 'marker-end="url(#a)"')]
    y = 3 * 21 + 17
    out += [f'<path d="M121 {y}v7h92.5v-11" fill="none" stroke="{HYPER}" stroke-width="1"/>',
            f'<circle cx="213.5" cy="{y - 8}" r="4.2" fill="#fff" stroke="{HYPER}" stroke-width="1"/>',
            f'<path d="M211.4 {y - 10.1}l4.2 4.2m0-4.2l-4.2 4.2" stroke="{HYPER}" stroke-width="1"/>',
            text(110, y + 10, "belief also multiplies", HYPER, "end")]
    return svg(257, 92, out)


def forest_row(out, x, y, m, half, color, val_x, lo_hi=None):
    a, b = lo_hi or (m - half, m + half)
    out += [line(x(a), y, x(b), y, color, 1.5, 'stroke-opacity=".5"'), dot(x(m), y, color, 2.9),
            text(val_x, y + 3.7, money(m), color, "end", True)]


def benchmark_chart(g):
    rows = (("m2_pool", "Belief Hypernetwork", HYPER), ("slot_pool", "Valuation Slots", SLOTS),
            ("raw_exog_pool", "Concatenated", INK), ("raw_bneck16_pool", "Compressed", INK),
            ("oracle", "Goal-Aware Oracle", SOFT))
    out, step, top, pw, bottom = [], 11.8, 15, 132, 15 + 11.8 * 5
    for r, (arm, name, color) in enumerate(rows):
        out.append(text(0, top + step * (r + .5) + 3.7, name, color, bold=arm in ("m2_pool", "slot_pool")))
    for p, (table, sub) in enumerate((("Matched", "trained against"), ("Legacy", "2 of 3 new"), ("Unseen", "2 of 3 new"))):
        x0 = 120 + p * (pw + 9)
        x = lambda v, x0=x0: x0 + (v + 4) * 3.3
        out += [text(x0, 9, SHOWN.get(table, table), bold=True, size=12), text(x0 + pw, 9, sub, SOFT, "end")]
        for v in (0, 10, 20):
            out += [line(x(v), top, x(v), bottom, INK if v == 0 else RULE, .5), text(x(v), bottom + 10.5, f"${v}", SOFT, "middle")]
        for r, (arm, _, color) in enumerate(rows):
            m, half = g[table, arm]
            y = top + step * (r + .5)
            if arm == "oracle":  # far off this scale, so an arrow
                out += [f'<path d="M{x(18):.1f} {y}h14m-3.4-2.6l3.6 2.6l-3.6 2.6" fill="none" stroke="{color}" stroke-width="1"/>',
                        text(x0 + pw, y + 3.7, money(m), color, "end", True)]
            else:
                forest_row(out, x, y, m, half, color, x0 + pw)
    return svg(534, bottom + 13, out)


def fairvalue_chart(c1):
    rows = {r["id"]: r for r in c1["rows"]}
    fixed = rows["C1a"]["per_seed"]
    slots = [a + b for a, b in zip(rows["C1d"]["per_seed"], fixed)]
    x = lambda v: 98 + v * 12.6
    out = []
    for v in (0, 3, 6, 9):
        out += [line(x(v), 0, x(v), 44, INK if v == 0 else RULE, .5), text(x(v), 54.5, f"${v}", SOFT, "middle")]
    for y, name, sub, xs, color in ((11, "Fair Value", "fixed rule", fixed, INK), (33, "Valuation Slots", "learned, PPO", slots, SLOTS)):
        m, half = t_ci(xs)
        out += [text(0, y - .5, name, color, bold=True), text(0, y + 9.8, sub, SOFT)]
        out += [dot(x(v), y + 5.5, color, 1.5, 'fill-opacity=".45"') for v in xs]
        out += [line(x(m - half), y - 1, x(m + half), y - 1, color, 1.5, 'stroke-opacity=".5"'), dot(x(m), y - 1, color, 2.9),
                text(257, y + 3, money(m), color, "end", True)]
    return svg(257, 57, out), {"fixed": mean(fixed), "slots": mean(slots)}


def clip_chart(curve):
    x = lambda c: 30 + (log10(c) - log10(.00625)) / log10(64) * 210
    y = lambda v: 40 - (v - 10) * 3.4
    out = [f'<rect x="{x(.00625) - 8}" y="0" width="{x(.025) - x(.00625) + 16:.1f}" height="40" fill="{HYPER}" fill-opacity=".09"/>',
           f'<rect x="{x(.2) - 8:.1f}" y="0" width="{x(.4) - x(.2) + 16:.1f}" height="40" fill="{BASE}" fill-opacity=".13"/>',
           text(x(.0125), 37, "low clip", HYPER, "middle", True), text(x(.283), 17.6, "standard", SOFT, "middle", True)]
    for v in (10, 15, 20):
        out += [line(22, y(v), 250, y(v)), text(18, min(y(v), 40) + 3.7, f"${v}", SOFT, "end")]
    points = " ".join(f"{x(p['clip']):.1f},{y(p['mean']):.1f}" for p in curve)
    out.append(f'<polyline points="{points}" fill="none" stroke="{INK}" stroke-width="1"/>')
    for p in curve:
        out += [line(x(p["clip"]), y(p["ci_lo"]), x(p["clip"]), y(p["ci_hi"]), INK, 1.5, 'stroke-opacity=".5"'), dot(x(p["clip"]), y(p["mean"]), INK)]
    out += [text(x(p["clip"]), 53, f'{p["clip"]:g}'.lstrip("0"), SOFT, "middle") for p in curve]
    return svg(257, 55, out)


def spread(ys, gap):
    """Push label heights apart to at least gap, keeping order."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for a, b in zip(order, order[1:]):
        out[b] = max(out[b], out[a] + gap)
    shift = mean(out[i] - ys[i] for i in order)
    return [v - shift for v in out]


def saturation_chart(sat):
    arms = (("m2_pool", HYPER, "Hypernetwork"), ("slot_pool", SLOTS, "Slots"), ("base_cc", BASE, "Yang (2026)"))
    out, lx = [], 0
    for arm, color, name in arms:
        out += [dot(lx + 3, 5.5, color, 2.9), text(lx + 9, 9.2, name, color, bold=True)]
        lx += {"Hypernetwork": 88, "Slots": 48}.get(name, 0)
    y = lambda v: 69.5 - (v + 10) * .86
    for p, table in enumerate(("Matched", "Unseen")):
        x0 = 20 + p * 122
        x = lambda u, x0=x0: x0 + 5 + (u - 1000) / 5000 * 64
        out.append(text(x0 if p == 0 else x0, 23, table, bold=True))
        for v in (0, 20, 40):
            out.append(line(x0, y(v), x0 + 74, y(v), INK if v == 0 else RULE, .5))
            if p == 0:
                out.append(text(x0 - 3, y(v) + 3.7, f"${v}", SOFT, "end"))
        for u in (1000, 3000, 6000):
            out.append(text(x(u), 81, f"{u // 1000}k", SOFT, "middle"))
        ends = spread([y(sat[a, table][-1][1]) for a, _, _ in arms], 10.4)
        ends = [v - max(0, max(ends) - 67) for v in ends]  # keep clear of the axis labels
        for (arm, color, _), ly in zip(arms, ends):
            pts = sat[arm, table]
            out.append(f'<polyline points="{" ".join(f"{x(u):.1f},{y(m):.1f}" for u, m, _ in pts)}" fill="none" stroke="{color}" stroke-width="1.4"/>')
            out += [dot(x(u), y(m), color, 2.3) for u, m, _ in pts]
            out.append(text(x(6000) + 8, ly + 3.7, money(pts[-1][1], plus=False), color, bold=True))
    return svg(257, 83, out)


def fcp_chart(contrasts):
    x = lambda v: 136 + v * 6.2
    out = [dot(3, 5.5, HYPER, 2.9), text(9, 9.2, "Hypernetwork", HYPER, bold=True), dot(91, 5.5, SLOTS, 2.9), text(97, 9.2, "Slots", SLOTS, bold=True)]
    for v in (-8, 0, 8):
        out += [line(x(v), 14, x(v), 71, INK if v == 0 else RULE, .5), text(x(v), 81, money(v)[:-3] if v else "$0", SOFT, "middle")]
    for r, table in enumerate(("Matched", "Legacy", "Unseen")):
        y = 18.5 + r * 20
        out.append(text(0, y + 8.7, SHOWN.get(table, table), bold=True))
        for k, (arm, color) in enumerate((("m2", HYPER), ("slot", SLOTS))):
            c = contrasts[f"fcp_vs_matched_{arm}|{table}"]
            forest_row(out, x, y + k * 10, c["mean"], None, color, 257, (c["lo"], c["hi"]))
    return svg(257, 83, out)


def clip_arch_chart(ca):
    """Pooled effect with its interval, and one small dot per agent under it."""
    x, bottom = lambda v: 97 + v * 6, 37.5
    out = []
    for v in (-5, 0, 5, 10):
        out += [line(x(v), 0, x(v), bottom, INK if v == 0 else RULE, .5),
                text(x(v), bottom + 10, money(v)[:-3] if v else "$0", SOFT, "middle")]
    for r, table in enumerate(("Matched", "Legacy", "Unseen")):
        y, (m, half, p) = r * 12.5 + 4.5, ca["pooled", table]
        out.append(text(0, y + 3.7, SHOWN.get(table, table), bold=True))
        forest_row(out, x, y, m, half, INK, 205)
        out.append(text(257, y + 3.7, f"p = {p:.3f}" if p < .1 else f"p = {p:.2f}", INK if p < .05 else SOFT, "end"))
        out += [dot(x(ca[a, table][0]), y + 5, c, 1.9) for a, c in (("base_cc", BASE), ("slot_pool", SLOTS), ("m2_pool", HYPER))]
    return svg(257, bottom + 12, out)


def fill(html, charts):
    for name, body in charts.items():
        html, n = re.subn(rf"(<!-- chart:{name} -->).*?(<!-- /chart -->)", lambda m: m[1] + body + m[2], html, flags=re.S)
        assert n == 1, f"chart slot {name} found {n} times"
    return html


# ---------- shell ----------
def load():
    j = lambda p: json.loads((R / p).read_text())
    levels = {}
    for f in (R / "t5894/confirm_optA").glob("*_h*_s*/result.json"):
        r = json.loads(f.read_text())
        levels[r["arm"], r["hidden"], r["seed"]] = {t: mean(v) for t, v in r["profit"].items()}
    clip_runs = {}
    for f in (R / "clip_x_arch/eval").glob("*.json"):
        r = json.loads(f.read_text())
        clip_runs[r["arch"], r["clip"], r["seed"]] = {t: mean(v) for t, v in r["profit"].items()}
    assert len(clip_runs) == 36
    d = {"clip_arch": clip_arch(clip_runs, j("clip_x_arch/summary.json")), "clip": j("t7607/scores.json")["scores"]["A"], "final": j("t7767/final.json"), "fcp": j("t7799/score.json"),
         "wm": j("t7768/summary.json"), "gated": j("t7766/summary.json"), "cue": j("cue_recall_v2/probe.json"),
         "c1": j("t7585/c1_score.json"), "bench": benchmark(levels)}
    d["sat"] = saturation(d["final"])
    return d


CHECK_JS = """(minPt) => {
  const bad = [], mm = 96 / 25.4, page = document.body.getBoundingClientRect();
  const main = document.querySelector('main'), pad = parseFloat(getComputedStyle(main).paddingBottom);
  const last = main.lastElementChild.getBoundingClientRect(), box = main.getBoundingClientRect();
  if (last.bottom > box.bottom - pad + 1) bad.push(`main overflows by ${((last.bottom - box.bottom + pad) / mm).toFixed(1)} mm`);
  const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  let min = 1e9;
  while (walk.nextNode()) {
    const n = walk.currentNode, el = n.parentElement;
    if (!n.data.trim()) continue;
    const s = el.closest('svg'), k = s ? s.getBoundingClientRect().width / s.viewBox.baseVal.width : 1;
    const pt = parseFloat(getComputedStyle(el).fontSize) * k * 0.75;
    min = Math.min(min, pt);
    if (pt < minPt - 0.01) bad.push(`${pt.toFixed(1)} pt: ${n.data.trim().slice(0, 40)}`);
    const r = document.createRange(); r.selectNodeContents(n);
    const b = r.getBoundingClientRect(), host = (s || el.closest('section') || page.constructor && document.body).getBoundingClientRect();
    if (b.left < host.left - 2 || b.right > host.right + 2) bad.push(`sticks out sideways: ${n.data.trim().slice(0, 40)}`);
  }
  const gaps = [...main.children].slice(1).map((e, i) => +((e.getBoundingClientRect().top - main.children[i].getBoundingClientRect().bottom) / mm).toFixed(1));
  return {bad, min, gaps, fonts: [...document.fonts].map(f => f.family + ' ' + f.weight + ' ' + f.status)};
}"""


def render(html_path, pdf, png, scale):
    from playwright.sync_api import sync_playwright
    px = lambda mm: round(mm * 96 / 25.4)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": px(W_MM), "height": px(H_MM)}, device_scale_factor=scale)
        page.goto(html_path.as_uri())
        page.evaluate("document.fonts.ready")
        report = page.evaluate(CHECK_JS, MIN_PT)
        page.pdf(path=pdf, width=f"{W_MM}mm", height=f"{H_MM}mm", print_background=True, prefer_css_page_size=True)
        page.screenshot(path=png)
        browser.close()
    return report


def page_sizes(pdf):
    from pypdf import PdfReader
    return [(float(p.mediabox.width) * 25.4 / 72, float(p.mediabox.height) * 25.4 / 72) for p in PdfReader(pdf).pages]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--copy-to", type=Path)
    ap.add_argument("--scale", type=float, default=2, help="PNG pixels per CSS pixel (2 is 192 dpi)")
    a = ap.parse_args()
    d, path = load(), HERE / "poster.html"
    html = path.read_text()
    bad = mismatches(html, raw_numbers(d))
    if bad:
        raise SystemExit("numbers differ from the raw files:\n  " + "\n  ".join(bad))
    fair, _ = fairvalue_chart(d["c1"])
    path.write_text(fill(html, {
        "deck": deck(), "interfaces": interfaces(), "benchmark": benchmark_chart(d["bench"]), "fairvalue": fair,
        "clip": clip_chart(d["clip"]["curve"]), "saturation": saturation_chart(d["sat"]), "fcp": fcp_chart(d["fcp"]["contrasts"]),
        "clip_arch": clip_arch_chart(d["clip_arch"])}))
    pdf, png = HERE / "poster_a1.pdf", HERE / "poster_a1.png"
    rep, sizes = render(path, pdf, png, a.scale), page_sizes(pdf)
    print(f"pages {len(sizes)}, " + ", ".join(f"{w:.2f} x {h:.2f} mm" for w, h in sizes))
    print(f"smallest text {rep['min']:.1f} pt (minimum {MIN_PT:.1f}), row gaps {rep['gaps']} mm, fonts {rep['fonts']}")
    if len(sizes) != 1 or abs(sizes[0][0] - W_MM) > .5 or abs(sizes[0][1] - H_MM) > .5:
        rep["bad"].append("the PDF is not one A1 portrait page")
    if rep["bad"]:
        raise SystemExit("layout problems:\n  " + "\n  ".join(rep["bad"]))
    if a.copy_to:
        for f in (pdf, png):
            shutil.copy2(f, a.copy_to / f.name)


if __name__ == "__main__":
    main()
