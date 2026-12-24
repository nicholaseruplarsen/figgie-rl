# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pymupdf", "fonttools", "brotli"]
# ///
"""Build the self-contained index.html from deck.src.html.

Every result in the deck is a {{token}} computed here from the raw JSON on main, so a slide cannot drift from its
data. Figures and fonts are inlined, so index.html opens offline.

    uv run assignments/slides/build_deck.py
"""
import base64
import html
import io
import json
import re
import sys
from pathlib import Path

import numpy as np

import opponents

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
T95 = {2: 12.706205, 5: 2.776445, 8: 2.364624}
ARMS = [("m2_pool", "Belief Hypernetwork"), ("slot_pool", "Valuation Slots"),
        ("raw_exog_pool", "Concatenated belief"), ("raw_bneck16_pool", "Compressed belief")]
TABLES = [("T_clean_rs", "Matched"), ("T_eval", "Legacy"), ("T_heldout", "Unseen")]
COLOR = {"m2_pool": "#0072B2", "slot_pool": "#009E73", "raw_exog_pool": "#B87A00", "raw_bneck16_pool": "#3A8FC4"}
SUIT = {
    "spade": "M12 2C9 7 3 10 3 15a4.5 4.5 0 0 0 7.8 3C10.700 20 10 21.500 8.500 22.500h7C14 21.500 13.300 20 13.200 18A4.500 4.500 0 0 0 21 15c0-5-6-8-9-13z",
    "club": "M12 2a4.600 4.600 0 0 0-3.900 7A4.600 4.600 0 1 0 10.700 16.800C10.600 19.500 10 21.300 8.500 22.500h7C14 21.300 13.400 19.500 13.300 16.800A4.600 4.600 0 1 0 15.900 9 4.600 4.600 0 0 0 12 2z",
    "heart": "M12 22C8 17.500 2.500 13.500 2.500 8.300A5 5 0 0 1 12 6a5 5 0 0 1 9.500 2.300C21.500 13.500 16 17.500 12 22z",
    "diamond": "M12 1.500 19.500 12 12 22.500 4.500 12z",
}


# ---------- core: numbers and charts, data in and strings out ----------
def interval(x):
    x = np.asarray(x, float)
    return x.mean(), T95[len(x)] * x.std(ddof=1) / len(x) ** 0.5


def money(v, sign=False, nd=2):
    s = "−" if round(v, nd) < 0 else ("+" if sign else "")
    return f"{s}${abs(v):.{nd}f}"


def num(v, nd=2):
    return ("−" if round(v, nd) < 0 else "") + f"{abs(v):.{nd}f}"


def bracket(lo, hi):
    return f"[{num(lo)}, {num(hi)}]"


def suit(name, size, cls=""):
    return f'<svg class="suit {cls}" width="{size}" height="{size}" viewBox="0 0 24 24" aria-hidden="true"><path d="{SUIT[name]}"/></svg>'


def ladder_svg(gains):
    """Paired gain over Yang, one panel per table, one row per interface."""
    W, x0, pw, gap, top, rh = 1152, 208, 288, 28, 64, 66
    lo, hi = -5, 25
    out = [f'<svg class="chart" width="{W}" height="{top + rh * 4 + 66}" viewBox="0 0 {W} {top + rh * 4 + 66}" role="img" aria-label="Profit gain over Yang PPO with 95% intervals">']
    for i, (_, name) in enumerate(ARMS):
        out.append(f'<text x="0" y="{top + rh * i + 40}" class="row">{name}</text>')
    bottom = top + rh * 4
    for j, (_, tab) in enumerate(TABLES):
        px = x0 + j * (pw + gap)
        X = lambda v: px + (v - lo) / (hi - lo) * pw
        out.append(f'<text x="{X(0):.1f}" y="30" class="head">{tab}</text>')
        for v in (0, 10, 20):
            out.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{top - 12}" y2="{bottom}" class="{"zero" if v == 0 else "grid"}"/>'
                       f'<text x="{X(v):.1f}" y="{bottom + 24}" class="tick" text-anchor="middle">{"+" if v else ""}{v}</text>')
        for i, (arm, _) in enumerate(ARMS):
            m, h = gains[arm, tab]
            y, c = top + rh * i + 36, COLOR[arm]
            faint = "" if m - h > 0 else ' opacity=".5"'
            out.append(f'<g{faint}><line x1="{X(m - h):.1f}" x2="{X(m + h):.1f}" y1="{y}" y2="{y}" stroke="{c}" stroke-width="3"/>'
                       f'<circle cx="{X(m):.1f}" cy="{y}" r="7" fill="{c}"/></g>'
                       f'<text x="{X(m + h) + 10:.1f}" y="{y + 6}" class="val{"" if m - h > 0 else " quiet"}">{"+" if m >= 0 else "−"}{abs(m):.2f}</text>')
    out.append(f'<text x="{x0}" y="{bottom + 56}" class="tick">Gain over Yang (2026) PPO, $ per game. Bars are 95% intervals. Faded points have an interval that is not above zero.</text></svg>')
    return "".join(out)


def belief_svg(d):
    """Goal-suit accuracy from the hand alone and with order flow."""
    W, H, l, r, t, b = 600, 340, 52, 148, 20, 56
    X = lambda v: l + v / 240 * (W - l - r)
    Y = lambda v: t + (0.6 - v) / 0.4 * (H - t - b)
    path = lambda ys: "M" + "L".join(f"{X(a):.1f} {Y(v):.1f}" for a, v in zip(d["t"], ys))
    out = [f'<svg class="chart" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="Goal-suit accuracy over the game">']
    for v in (0.2, 0.3, 0.4, 0.5, 0.6):
        out.append(f'<line x1="{l}" x2="{W - r}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="grid"/><text x="{l - 10}" y="{Y(v) + 5:.1f}" class="tick" text-anchor="end">{v:.0%}</text>')
    for v in (0, 60, 120, 180, 240):
        out.append(f'<text x="{X(v):.1f}" y="{H - b + 24}" class="tick" text-anchor="middle">{v}</text>')
    out.append(f'<text x="{X(120):.1f}" y="{H - 8}" class="tick" text-anchor="middle">Tick of the game</text>')
    out.append(f'<line x1="{l}" x2="{W - r}" y1="{Y(.25):.1f}" y2="{Y(.25):.1f}" stroke="#6B635C" stroke-dasharray="4 5"/><text x="{W - r + 12}" y="{Y(.25) + 5:.1f}" class="tick">chance, 25%</text>')
    out.append(f'<path d="{path(d["hand_acc"])}" fill="none" stroke="#6B635C" stroke-width="3"/><path d="{path(d["flow_acc"])}" fill="none" stroke="#660874" stroke-width="4"/>')
    for ys, lab, c in ((d["flow_acc"], "with order flow", "#660874"), (d["hand_acc"], "own hand only", "#4A443F")):
        y = Y(ys[-1])
        out.append(f'<circle cx="{X(240):.1f}" cy="{y:.1f}" r="5" fill="{c}"/><text x="{W - r + 12}" y="{y:.1f}" class="big" fill="{c}">{ys[-1]:.1%}</text><text x="{W - r + 12}" y="{y + 20:.1f}" class="tick">{lab}</text>')
    return "".join(out) + "</svg>"


def clip_svg(curve):
    W, H, l, b, t = 408, 236, 34, 48, 26
    step = (W - l) / len(curve)
    Y = lambda v: t + (24 - v) / 24 * (H - t - b)
    out = [f'<svg class="chart" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="Test profit by clip value">']
    for v in (0, 10, 20):
        out.append(f'<line x1="{l}" x2="{W}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="{"zero" if v == 0 else "grid"}"/><text x="{l - 8}" y="{Y(v) + 5:.1f}" class="tick" text-anchor="end">{v}</text>')
    for i, c in enumerate(curve):
        k = c["clip"]
        col = "#660874" if k <= 0.025 else "#6B635C" if k >= 0.2 else "#C9C1B8"
        x = l + step * (i + 0.5)
        out.append(f'<rect x="{x - 17:.1f}" y="{Y(c["mean"]):.1f}" width="34" height="{Y(0) - Y(c["mean"]):.1f}" fill="{col}"/>'
                   f'<text x="{x:.1f}" y="{Y(c["mean"]) - 8:.1f}" class="tick" text-anchor="middle">{c["mean"]:.1f}</text>'
                   f'<text x="{x:.1f}" y="{H - b + 20}" class="tick small" text-anchor="middle">{f"{k:.5f}".rstrip("0")}</text>')
    out.append(f'<text x="{l}" y="{H - 6}" class="tick">Clip value ε, test profit in $ per game</text></svg>')
    return "".join(out)


# ---------- shell: read, inline, write ----------
def load(p):
    return json.loads((ROOT / p).read_text())


def b64(data, mime):
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def figure(path, crop=None):
    """A main-branch figure PDF as vector SVG. crop = (y0, y1) in PDF points."""
    import pymupdf
    page = pymupdf.open(ROOT / path)[0]
    svg = page.get_svg_image(text_as_path=True)
    y0, y1 = crop or (0, page.rect.height)
    w = page.rect.width
    svg = re.sub(r"<svg([^>]*?)>", lambda m: "<svg" + re.sub(r'\s(width|height|viewBox)="[^"]*"', "", m[1])
                 + f' width="{w}" height="{y1 - y0}" viewBox="0 {y0} {w} {y1 - y0}">', svg, count=1)
    return b64(svg.encode(), "image/svg+xml")


def font(name, chars):
    from fontTools import subset
    src = next(Path.home().glob(f".cache/tectonic/bundles/data/*/SourceSansPro-{name}.otf"), None)
    out = HERE / "fonts" / f"SourceSansPro-{name}.otf"
    if src and not out.exists():
        out.parent.mkdir(exist_ok=True)
        out.write_bytes(src.read_bytes())
    opt = subset.Options()
    opt.flavor, opt.layout_features = "woff2", ["*"]
    f = subset.load_font(str(out), opt)
    s = subset.Subsetter(opt)
    s.populate(text=chars)
    s.subset(f)
    missing = {c for c in chars if ord(c) not in f.getBestCmap() and not c.isspace()}
    if missing:
        print(f"{name}: no glyph for {sorted(missing)}", file=sys.stderr)
    buf = io.BytesIO()
    subset.save_font(f, buf, opt)
    return b64(buf.getvalue(), "font/woff2")


def tokens():
    t = {}
    # T-5894
    def runs(arm, tab):
        return np.array([np.mean([np.mean(load(f"results/t5894/confirm_optA/{arm}_h{h}_s{s}/result.json")["profit"][tab])
                                  for h in (128, 512)]) for s in range(301, 309)])
    gains = {}
    for key, tab in TABLES:
        base = runs("base_cc", key)
        for arm in [a for a, _ in ARMS] + ["oracle"]:
            gains[arm, tab] = interval(runs(arm, key) - base)
            m, h = gains[arm, tab]
            t[f"L.{arm}.{tab}.abs"] = money(m)
            t[f"L.{arm}.{tab}.pm"] = f"{money(m, True)} ± {h:.2f}"
    t["share"] = f'{100 * gains["m2_pool", "Matched"][0] / gains["oracle", "Matched"][0]:.1f}%'
    t["ladder"] = ladder_svg(gains)
    # belief
    b = load("results/proposal_revelation.json")
    t["belief"] = belief_svg(b)
    t["acc.hand"], t["acc.flow"] = f'{b["hand_acc"][-1]:.1%}', f'{b["flow_acc"][-1]:.1%}'
    # T-7585
    c1 = load("results/t7585/c1_score.json")
    row = {r["id"]: r for r in c1["rows"]}
    ppo, h = interval([c1["rl_level"][f"slot_pool_s{s}"] - c1["rl_level"][f"base_cc_s{s}"] for s in range(301, 309)])
    fv = row["C1a"]
    t |= {"fv": money(fv["obs"], True), "fv.ci": bracket(*fv["ci95"]), "ppo": money(ppo, True), "ppo.ci": bracket(ppo - h, ppo + h),
          "ppo.x": f'{ppo / fv["obs"]:.1f}', "diff": money(row["C1d"]["obs"], True), "diff.ci": bracket(*row["C1d"]["ci95"])}
    cue = load("results/cue_recall_v2/probe.json")["cells"]
    for core in ("mingru", "gru"):
        for at in (60, 239):
            t[f"cue.{core}.{at}"] = f'{np.mean(cue[f"{core}@{at}"]["acc"]):.1f}%'
    # T-7607
    A = load("results/t7607/scores.json")["scores"]["A"]
    t |= {"clip": money(A["primary"]["mean"], True), "clip.abs": money(A["primary"]["mean"]), "clip.ci": bracket(A["primary"]["ci_lo"], A["primary"]["ci_hi"]),
          "clip.p": f'{A["p_adj"]:.4f}', "clip.svg": clip_svg(sorted(A["curve"], key=lambda c: c["clip"]))}
    # T-7767
    s = load("results/t7767/final.json")
    t["sat.n"] = str(sum(r["saturated_at"] is not None for r in s["runs"].values()))
    t["sat.of"] = str(len(s["runs"]))
    for arm in ("base_cc", "slot_pool", "m2_pool", "oracle"):
        for tab in ("Matched", "Unseen"):
            for u in ("1000", "6000"):
                t[f"S.{arm}.{tab}.{u}"] = money(np.mean(s["levels"][u][f"{arm}_{tab}"]))
            g = s["gains"]["6000-1000"][f"{arm}_{tab}"]
            t[f"S.{arm}.{tab}.d"], t[f"S.{arm}.{tab}.ci"] = money(g["mean"], True), bracket(*g["ci"])
    # T-7766 and T-7768
    g = load("results/t7766/summary.json")["primary"]
    for p, tab in (("P1", "Matched"), ("P2", "Legacy"), ("P3", "Unseen")):
        assert g[p]["table"] == tab
        t[f"G.{tab}"], t[f"G.{tab}.ci"] = money(g[p]["mean"], True), bracket(*g[p]["ci95"])
    w = load("results/t7768/summary.json")
    skill = [v["obs"] for k, v in w["manipulation"]["rows"].items() if "shuf" not in k]
    t |= {"wm.ok": str(sum(x > 0.05 for x in skill)), "wm.n": str(len(skill)), "wm": money(w["primary"]["P1"]["mean"], True),
          "wm.ci": bracket(*w["primary"]["P1"]["ci95"])}
    # T-7799
    f = load("results/t7799/score.json")["contrasts"]
    for arm in ("slot", "m2"):
        for tab in ("Matched", "Legacy", "Unseen"):
            c = f[f"fcp_vs_matched_{arm}|{tab}"]
            t[f"F.{arm}.{tab}"], t[f"F.{arm}.{tab}.ci"] = money(c["mean"], True), bracket(c["lo"], c["hi"])
    c = f["m2_vs_slot_fcp|Unseen"]
    t["F.vs"], t["F.vs.ci"] = money(c["mean"], True), bracket(c["lo"], c["hi"])
    # T-7798
    x = load("results/clip_x_arch/summary.json")
    for r in x["pooled"]:
        k = f"P.{r['label']}"
        t[k], t[k + ".h"], t[k + ".p"] = money(r["mean"], True), f"{r['half']:.2f}", f"{r['p_holm']:.3f}"
        t[k + ".abs"] = money(r["mean"])
        assert (r["verdict"] == "unresolved") == (r["label"] == "Matched")
    won = {(r["arch"], r["label"]): r for r in x["cells"] if r["verdict"] != "unresolved"}
    assert won.keys() == {("slot_pool", "Matched"), ("m2_pool", "Unseen")}
    for (arm, tab), r in won.items():
        t[f"P.{arm}.{tab}"], t[f"P.{arm}.{tab}.p"] = money(r["mean"], True), f"{r['p_holm']:.3f}"
    # opponents: the T-5894 belief encoder's read, and the bots themselves
    e = load("results/unseen_adapt/summary.json")["stageA"]["scores"]
    f = opponents.facts()
    t["opp.known"] = opponents.known_svg(f)
    t["opp.unseen"] = opponents.unseen_svg(f, {tab: e[key]["pool_quotes_trades"]["t239"]["delta_bits"] for key, tab in TABLES})
    pay = {n: v[0] for n, v in f["limits"].items()}
    rest = [v for n, v in pay.items() if n not in ("fb.PotMM",)]
    t["opp.pot"], t["opp.rest"] = f"${pay['fb.PotMM']}", f"${max(rest)}"
    # art
    for n in SUIT:
        for size in (20, 28, 40, 96):
            t[f"{n}.{size}"] = suit(n, size)
    fig = "assignments/final/figures/"
    t |= {"img.arch": figure("assignments/final/figs_paper/fig1_arch_interfaces.pdf"), "img.cxa": figure(fig + "fig_clip_x_arch.pdf"),
          "img.fv": figure(fig + "fig_fairvalue_vs_slot_ppo.pdf"), "img.hp": figure(fig + "fig_hyperparam_constellation.pdf"),
          "img.fcp": figure(fig + "fig_fcp_diverse_opponents.pdf"), "img.gate": figure("results/t7766/fig_id_ood.pdf"),
          "img.wm": figure("results/t7768/fig_world_model.pdf"), "img.logo": figure("assignments/poster/tsinghua-logo.pdf"),
          "img.sat1": figure("results/t7767/saturation_light.pdf", (3, 138)),
          "img.sat2": figure("results/t7767/saturation_light.pdf", (146, 278.8)),
          "img.satx": figure("results/t7767/saturation_light.pdf", (377.2, 401))}
    return t


def main():
    t = tokens()
    src = (HERE / "deck.src.html").read_text()
    used = set(re.findall(r"\{\{([^}]+)\}\}", src)) - {"font.400", "font.600"}
    if used - t.keys():
        sys.exit(f"unknown tokens: {sorted(used - t.keys())}")
    page = re.sub(r"\{\{([^}]+)\}\}", lambda m: t.get(m[1], m[0]), src)
    chars = "".join(sorted(set(html.unescape(re.sub(r"data:[^\"')]+", "", page))) | {chr(c) for c in range(32, 127)}))
    page = page.replace("{{font.400}}", font("Regular", chars)).replace("{{font.600}}", font("Semibold", chars))
    (HERE / "index.html").write_text(page)
    print(f"index.html: {page.count('<section class=')} slides, {len(page) / 1e6:.1f} MB")
    for k in sorted(used):
        if len(t[k]) < 60 and "<" not in t[k]:
            print(f"  {k:24} {t[k]}")


if __name__ == "__main__":
    main()
