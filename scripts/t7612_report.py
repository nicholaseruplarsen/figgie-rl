"""Write results/t7612/README.md: inventory, values, cells left out and the leaderboard gap, from the saved CSVs."""
import collections
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import t7612_core as C  # noqa: E402
from t7612_figures import RES, estimates, load, scores_by_arm  # noqa: E402
from t7612_spec import EXCLUDED, GAMES, VARIANTS  # noqa: E402

L34 = ("liars_dice_3p", "liars_dice_4p")


def table(head, rows):
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in (head, ["---"] * len(head), *rows))


def ci(e, f="{:.1f}"):
    return f"{f.format(e.mean)} [{f.format(e.lo)}, {f.format(e.hi)}]"


def swapped_gap(gap, controls):
    """The gap if 3p/4p Liar's Dice used the shuffled-belief control, on the board's (uniform - x)/(uniform - rppo)."""
    out = dict(gap)
    for g in L34:
        m = {a: C.t_interval(v.values()).mean for (k, a), v in controls.items() if k == g}
        out[g] = gap[g] - (m["Uniform"] - m["Concat-Shuf1"]) / (m["Uniform"] - m["RPPO"])
    return out


def main():
    S = scores_by_arm(load("per_seed.csv"))
    est = estimates(S)
    inv = [[g.label, d, f"`{a}`", f"`{g.baseline}`", " ".join(map(str, sorted(S[g.key, a]))),
            {"trained": f"`{g.oracle}`, trained", "clairvoyant": "zero regret, exact", "none": "none"}[g.group],
            g.opponents, f"`{g.source}`"] for g in GAMES for d, a in g.arms.items()]
    notes = [[g.label, g.baseline_note] for g in GAMES]
    vals = [[r["game"].label, r["design"], r["n"], ci(r["raw"], "{:.3f}"),
             ci(r["oracle_raw"], "{:.3f}") if "share" in r else "", ci(r["share"]) if "share" in r else ""] for r in est]
    F = collections.defaultdict(dict)
    for r in load("figgie_new_opponents.csv"):
        F[r["table"], r["width"], r["arm"]][int(r["seed"])] = float(r["score"])
    new = []
    for t in ("T_eval", "T_heldout"):
        g = {w: C.paired_gain(F[t, w, "m2_pool"], F[t, w, "base_cc"], "higher") for w in ("128", "512")}
        new.append([f"`{t}`"] + [ci(C.t_interval(v.values()), "{:.2f}")
                                 for v in (g["128"], g["512"], C.mean_by_seed(list(g.values())))])
    board = collections.defaultdict(dict)
    entry = {}
    for r in load("leaderboard.csv"):
        board[r["family"]][r["game"]] = float(r["normalized"])
        entry[r["family"], r["game"]] = r["entry"]
    gap = C.gap_by_game(board["Belief-Hypernet"], board["Baseline"])
    n = len(gap)
    diffs = {r["game"]: r["diff"] for r in gap}
    total = sum(diffs.values()) / n
    without = sum(v for g, v in diffs.items() if g not in L34) / (n - 2)
    swap = sum(swapped_gap(diffs, scores_by_arm(load("liars_multiplayer_controls.csv"))).values()) / n
    rows = [[r["game"], f"`{entry['Belief-Hypernet', r['game']]}` {r['a']:.3f}",
             f"`{entry['Baseline', r['game']]}` {abs(r['b']):.3f}", f"{r['diff']:+.3f}", f"{100 * r['share']:.1f}%"]
            for r in gap]
    text = f"""# Belief designs and tuner trials, redrawn from saved data (T-7612)

Everything here is recomputed from saved files. Nothing was trained or evaluated. Captions are in `captions.md`.

    python scripts/t7612_extract.py --iig <iig-belief> --protein <e1> --random <e1_random> --leaderboard <json>
    python scripts/t7612_figures.py && python scripts/t7612_report.py

## Inventory of plotted cells

{table(["game", "design", "arm", "no-belief baseline", "seeds", "oracle", "evaluation opponents", "source"], inv)}

## Is the baseline the same network without the belief?

{table(["game", "what the baseline shares with the design"], notes)}

In Figgie, Leduc and Liar's Dice the baseline keeps a card-counting prior, so the gain is that of a learned belief.

## Values

Means over seeds with 95% t intervals. The share is computed within each seed and then averaged.

{table(["game", "design", "seeds", "gain, raw units", "oracle gain, raw units", "% of oracle gain"], vals)}

## Figgie against new opponents

The Figgie rows above use the familiar opponents of `T_clean_rs`. This is Belief-Hypernet's gain over the same baseline,
in dollars per game with 95% intervals over 8 seeds, on the two tables with new opponents. Averaged over the widths,
neither gain can be told apart from zero.

{table(["table", "width 128", "width 512", "mean of both widths"], new)}

## Names

Designs are named by mechanism. For Leduc and Liar's Dice the leaderboard calls `vi` Concat-Belief and `m1`
Valuation-Slots. Here `vi` is Valuation-Slots, because it puts the learned belief into the value inputs as Figgie's slot
arm does. `m1` is Belief-Mixture Heads, a vote over frozen heads that were trained on the true hidden state.

## Left out

{table(["leaderboard game", "design", "why"], [[", ".join(g), d, w] for g, d, w in EXCLUDED])}

Not trained or not evaluated: Valuation-Slots for Hanabi with unseen partners (2, 3 and 4 players) and Concat-Belief for
3 and 4 player Hanabi. No cell was dropped for having under 3 seeds. These other arms of plotted games were also left out:

{table(["game", "arm", "why"], VARIANTS)}

## Why Belief-Hypernet leads Baseline on the leaderboard

The lead is {total:.3f} on average over {n} shared games. Scores there are (score - floor) / (PPO - floor).

{table(["game", "Belief-Hypernet", "Baseline", "difference", "share of the lead"], rows)}

Liar's Dice with 3 and 4 players gives {100 * sum(r['share'] for r in gap if r['game'] in L34):.0f}% of the lead. The
Baseline row there is `uniform`, a random player that is also the floor, so it scores 0 by construction. Over the other
{n - 2} games the lead is {without:.3f}. With the shuffled-belief control `Concat-Shuf1` as the Baseline in those two
games, the lead over all {n} games is {swap:.3f}. The cause is the choice of baseline. The normalisation
only sets its size, because a random player is worth 0 and PPO is worth 1. Figgie gives most of the rest, and
that row compares a width 512 Hypernet with a width 128 Baseline.

The leaderboard's Baseline is not one network. It is a rule or a control that changes from game to game, as the entries
above show. The matched baselines in the inventory replace it in the figures.
"""
    (RES / "README.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
