"""Collect saved per-seed scores and tuner trials into results/t7612/data (reads files only, trains nothing).

    python scripts/t7612_extract.py --iig <iig-belief checkout> --protein <e1 dir> --random <e1_random dir> \
        --leaderboard <saved /api/combined/leaderboard json>
"""
import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import t7612_core as C  # noqa: E402
from t7612_spec import EXCLUDED, GAMES, HUB  # noqa: E402

OUT = ROOT / "results/t7612/data"
REV = "7de56ef"
SUITES = ("switch_h25", "switch_h100", "drift_continuous", "heldout", "exploiter")
CELLS = [(core, opt) for core in ("none", "mingru") for opt in ("adamw", "muon")]


def arm_value(game, doc, arm):
    """Pure: one arm's score in one parsed source file."""
    if game.startswith("figgie"):
        return doc["mean"]["T_clean_rs"]
    if game == "hanabi_sp":
        return doc["eval_mean"]
    if game.startswith("hanabi"):
        return doc["agents"][arm]["ood"]
    if game in ("adaptive_rps", "leduc_ns", "liars_dice_ns"):
        return doc["agents"][arm]["regret"]
    return doc["eval_mean"][arm]


def seed_scores(g, arm, read):
    """{seed: score}, mean over suites where the source has several files per seed."""
    out = {}
    seeds = range(301, 309) if g.key.startswith("figgie") else (0, 2, 3, 4, 5) if g.key == "adaptive_rps" else range(5)
    for s in seeds:
        path = g.source.replace("<arm>", arm).replace("<seed>", str(s))
        paths = [path.replace("<suite>", u) for u in SUITES] if "<suite>" in path else [path]
        v = [arm_value(g.key, read(p), arm) for p in paths]
        out[s] = math.fsum(v) / len(v)
    return out


def check_coverage(board):
    """Every leaderboard cell must be plotted, be the matched baseline or oracle, or be listed as left out."""
    out = {(h, d) for hs, d, _ in EXCLUDED for h in hs}
    designs = {g.key: set(g.arms) for g in GAMES}
    missing = []
    for r in board["rows"]:
        for h in r["games"]:
            fam = r["arch_family"]
            ok = (h, fam) in out or (h, "all designs") in out or (fam == "PPO" and h in HUB) or any(
                fam in designs[k] for k in HUB.get(h, ()))
            if not ok:
                missing.append((h, fam))
    if missing:
        raise SystemExit(f"cells neither plotted nor listed as left out: {missing}")


def write(name, rows):
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{name}: {len(rows)} rows")


def main():
    ap = argparse.ArgumentParser()
    for k in ("iig", "protein", "random", "leaderboard"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cache = {}

    def read(p):
        if p not in cache:
            if p.startswith("iig-belief@"):
                txt = subprocess.check_output(["git", "-C", str(a.iig), "show", f"{REV}:{p.split(':', 1)[1]}"])
            else:
                txt = (ROOT / p).read_text()
            cache[p] = json.loads(txt)
        return cache[p]

    rows = []
    for g in GAMES:
        arms = {g.baseline, *g.arms.values()} | ({g.oracle} if g.oracle not in ("", "0") else set())
        for arm in sorted(arms):
            rows += [dict(game=g.key, arm=arm, seed=s, score=repr(v)) for s, v in seed_scores(g, arm, read).items()]
    write("per_seed.csv", rows)

    # Figgie against opponents outside the main table, for the caption's limit on figure 1
    write("figgie_new_opponents.csv", [
        dict(table=t, width=w, arm=arm, seed=s, score=repr(read(
            f"results/t5894/confirm_optA/{arm}_h{w}_s{s}/result.json")["mean"][t]))
        for t in ("T_eval", "T_heldout") for w in (128, 512) for arm in ("base_cc", "m2_pool") for s in range(301, 309)])

    trials = []
    for tuner, d in (("random", a.random), ("protein", a.protein)):
        for core, opt in CELLS:
            rec = [json.loads(x) for x in open(d / f"{core}-{tuner}-{opt}" / "trials.jsonl") if x.strip()]
            trials += [dict(tuner=tuner, core=core, opt=opt, **t) for t in C.parse_trials(rec)]
    write("trials.csv", trials)

    board = json.loads(a.leaderboard.read_text())
    check_coverage(board)
    write("leaderboard.csv", [dict(family=r["arch_family"], game=h, entry=c["entry"], normalized=repr(c["normalized"]))
                              for r in board["rows"] for h, c in r["games"].items()])
    # the 3 and 4 player Liar's Dice controls that the leaderboard's Baseline row does not show
    ctl = []
    for p in (3, 4):
        for arm in ("Uniform", "RPPO", "Concat-Shuf1", "Concat-Shuf2", "Belief-Hypernet"):
            for s in range(5):
                doc = read(f"iig-belief@{REV}:results/multiplayer_hanabi_liars/liars_{p}p_s{s}.json")
                v = [u[arm]["regret"] for u in doc["suites"].values()]
                ctl.append(dict(game=f"liars_dice_{p}p", arm=arm, seed=s, score=repr(math.fsum(v) / len(v))))
    write("liars_multiplayer_controls.csv", ctl)


if __name__ == "__main__":
    main()
