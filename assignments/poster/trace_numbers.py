"""Check every number printed on the poster against the raw saved result it comes from. Read-only.

  python3 assignments/poster/trace_numbers.py > assignments/poster/trace_output.txt

The printed values are read from the poster source (poster.tex, interfaces.tex, chart_*.tex). The other side is
recomputed here from saved per-game profits, file counts and the game engine, never from the paper, a summary
file or make_charts.py. Standard library only, nothing is trained or evaluated. Exits 1 on a mismatch or a
missing file. The follow-up section (added later) reads each study's saved result file.
Commits 6c020fc, f708f3f and 4411044 must be fetched (branches of the private remote).
"""
import ast
import json
import re
import subprocess
import sys
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = "results/t5894/confirm_optA"
ORACLE, INTERIM, LONG = "f708f3f", "6c020fc", "4411044"   # true-suit study, first partial upload of the benchmark
T7 = 2.364624                            # 97.5% t quantile, 7 degrees of freedom
WORDS = {"two": 2, "three": 3, "four": 4, "eight": 8}
ARMS = {"Belief Hypernetwork": "m2_pool", "Valuation Slots": "slot_pool", "Concatenated": "raw_exog_pool",
        "Compressed": "raw_bneck16_pool"}


# ---------- core ----------
def interval(xs):
    return mean(xs), T7 * stdev(xs) / sqrt(len(xs))


def pm(stat, digits=2):
    return tuple(f"{x:.{digits}f}".replace("-0.00", "0.00") for x in stat)


def num(s):
    return s.replace("−", "-").replace("+", "").replace("\\", "").replace("$", "").replace(",", "")


def chart_rows(tex):
    """[(design, mean, half width)] in drawing order, from a chart's TikZ."""
    names = re.findall(r"\\node\[rowlabel[^{]*\{([^}]*)\}", tex)
    vals = re.findall(r"\\node\[value[^{]*\{([+−])\\\$(\d+\.\d+) ± (\d+\.\d+)\}", tex)
    assert len(names) == len(vals)
    return [(n, num(s + m), h) for n, (s, m, h) in zip(names, vals)]


# ---------- shell ----------
def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True)


def constant(path, name):
    """A literal assigned at the top level of a Python file, without importing it."""
    for node in ast.parse((ROOT / path).read_text()).body:
        target = node.targets[0] if isinstance(node, ast.Assign) else getattr(node, "target", None)
        if getattr(target, "id", None) == name:
            return ast.literal_eval(node.value)
    raise KeyError(name)


def main():
    poster, boxes = (HERE / "poster.tex").read_text(), (HERE / "interfaces.tex").read_text()
    out = []

    def check(what, printed, got, source):
        out.append((what, printed, got, source, printed == got))

    def find(pattern, text=poster):
        m = re.findall(pattern, text)
        assert len(m) == 1, (pattern, m)
        return m[0]

    # ----- the 112 benchmark runs
    runs = {}
    for f in sorted((ROOT / RUNS).glob("*/result.json")):
        r = json.loads(f.read_text())
        arm, width, seed = re.fullmatch(r"(.+)_h(\d+)_s(\d+)", f.parent.name).groups()
        assert (r["hidden"], r["seed"], r["block"]) == (int(width), int(seed), "confirm"), f
        runs[arm, int(width), int(seed)] = r
    arms, widths, seeds = (sorted({k[i] for k in runs}) for i in range(3))
    assert len(runs) == len(arms) * len(widths) * len(seeds)
    for s in seeds:                                              # same deals for every agent within a seed
        assert len({tuple(r["deals"]) for k, r in runs.items() if k[2] == s}) == 1

    def gain(arm, table):
        """Per seed: deal-by-deal difference to the card-counting agent, averaged over deals, then widths."""
        return [mean(mean(a - b for a, b in zip(runs[arm, h, s]["profit"][table],
                                                runs["base_cc", h, s]["profit"][table], strict=True))
                     for h in widths) for s in seeds]

    new = chart_rows((HERE / "chart_new.tex").read_text())
    for label, table, rows in (("familiar", "T_clean_rs", chart_rows((HERE / "chart_familiar.tex").read_text())),
                               ("Table A", "T_eval", new[:4]), ("Table B", "T_heldout", new[4:])):
        assert [r[0] for r in rows] == list(ARMS)
        for name, m, h in rows:
            stat = interval(gain(ARMS[name], table))
            src = f"{RUNS}/{{{ARMS[name]},base_cc}}_h{{128,512}}_s{{301..308}}/result.json  profit.{table}"
            check(f"{label}, {name}, mean", m, pm(stat)[0], src)
            check(f"{label}, {name}, ±", h, pm(stat)[1], src)
            if name == "Belief Hypernetwork" and label != "familiar":
                check(f"{label}, {name}, not distinguishable from zero", "covers 0",
                      "covers 0" if abs(stat[0]) < stat[1] else "excludes 0", src)
            elif label == "Table A":
                check(f"{label}, {name}, still gains", "above 0", "above 0" if stat[0] > stat[1] else "not", src)

    src = f"{RUNS}/{{oracle,base_cc}}_h{{128,512}}_s{{301..308}}/result.json  profit.T_clean_rs"
    top = gain("oracle", "T_clean_rs")
    m, h = find(r"shown the goal suit gains \+\\\$(\d+\.\d+) ± (\d+\.\d+)")
    check("shown the goal suit, mean", m, pm(interval(top))[0], src)
    check("shown the goal suit, ±", h, pm(interval(top))[1], src)
    share = interval([100 * a / b for a, b in zip(gain("m2_pool", "T_clean_rs"), top)])
    m, h = find(r"earns (\d+\.\d+)\\% ± (\d+\.\d+)\\% of that")
    src = src.replace("{oracle,", "{m2_pool,oracle,")
    check("Hypernetwork share %, mean of per-seed ratios", m, pm(share, 1)[0], src)
    check("Hypernetwork share %, ±", h, pm(share, 1)[1], src)

    src = f"{RUNS}/*/result.json"
    check("training seeds", WORDS[find(r"over (\w+) training seeds")], len(seeds), src)
    check("network sizes", WORDS[find(r"over (\w+) network sizes")], len(widths), src + "  hidden")
    lengths = {len(r["profit"][t]) for r in runs.values() for t in ("T_clean_rs", "T_eval", "T_heldout")}
    check("deals per seed", int(num(find(r"compared on the same ([\d,]+) deals"))), *lengths, src + "  profit")
    check("designs compared", WORDS[find(r"One belief, (\w+) ways")], len([a for a in arms if a in ARMS.values()]), src)
    part = re.findall(r"_h(\d+)_s(\d+)/result\.json", git("ls-tree", "-r", "--name-only", INTERIM, RUNS + "/"))
    after, of = find(r"after (\w+) of (\w+) seeds")
    src = f"{INTERIM}:{RUNS}/  ({len(part)} runs, the first upload)"
    check("early look, seeds seen at width 512", WORDS[after], len({s for h, s in part if h == "512"}), src)
    check("early look, seeds in total", WORDS[of], len(seeds), f"{RUNS}/*/result.json")

    # ----- the fixed trading rule on Table B
    blocks = [json.loads(git("show", f"{ORACLE}:out/t7569/k{k}.json")) for k in range(1, 9)]
    told = interval([mean(a - b for a, b in zip(b_["profit"]["T_heldout"]["oracle"], b_["profit"]["T_heldout"]["hand"],
                                                strict=True)) for b_ in blocks])
    m, h = find(r"earns \\\$(\d+\.\d+) ± (\d+\.\d+) more when told")
    src = f"{ORACLE}:out/t7569/k{{1..8}}.json  profit.T_heldout"
    check("fixed rule told the suit, mean", m, pm(told)[0], src)
    check("fixed rule told the suit, ±", h, pm(told)[1], src)

    files = json.loads((HERE / "fixed_rule_profits.json").read_text())["files"].values()
    raw = {(r["seed"], r["mode"]): r["profit"] for r in files}
    learned = {mode: interval([mean(a - b for a, b in zip(raw[s, mode], raw[s, "expert:hand"], strict=True))
                               for s in seeds]) for mode in ("expert:dr", "match", "trk")}
    m, h = find(r"at most \\\$(\d+\.\d+) ± (\d+\.\d+) more with our learned")
    src = "assignments/poster/fixed_rule_profits.json  (per-game copy of eval_fv/fv_s{301..308}__{trk,expert-hand}.json)"
    check("fixed rule, best of three learned beliefs, mean", m, pm(max(learned.values()))[0], src)
    check("fixed rule, best of three learned beliefs, ±", h, pm(max(learned.values()))[1], src)
    sets, deals = find(r"Here ± is over (\w+) sets of ([\d,]+) deals")
    src = f"{ORACLE}:out/t7569/k*.json and fixed_rule_profits.json"
    check("fixed rule, sets of deals", {WORDS[sets]}, {len(blocks), len({s for s, _ in raw})}, src)
    check("fixed rule, deals per set", {int(num(deals))},
          {len(b["profit"]["T_heldout"][a]) for b in blocks for a in ("oracle", "hand")} | {len(v) for v in raw.values()}, src)

    # ----- the opponents
    tables = constant("figgie/rl/neon_belief.py", "TABLES")
    pool = set(constant("figgie/rl/train.py", "HEUR_POOLS")["tclean"])
    assert {r["heur_pool"] for r in runs.values()} == {"tclean"}
    few, seats = find(r"where (\w+) of the (\w+) opponents were never trained against")
    src = "figgie/rl/neon_belief.py TABLES, figgie/rl/train.py HEUR_POOLS"
    for label, table in (("Table A", "T_eval"), ("Table B", "T_heldout")):
        check(f"{label}, opponents never trained against", f"{WORDS[few]} of {WORDS[seats]}",
              f"{len(set(tables[table]) - pool)} of {len(tables[table])}", src)

    # ----- the game
    sys.path.insert(0, str(ROOT))
    sys.dont_write_bytecode = True
    from figgie import engine                                    # constants only, no game is played
    src = "figgie/engine.py"
    cards = dict(re.findall(r"(♠|♣|♥|♦)/(\d+)/", poster))
    deck = tuple(int(cards[s]) for s in "♠♣♥♦")                  # engine order: spades, clubs, hearts, diamonds
    goal = engine.DECK_GOAL[engine.DECKS.index(deck)] if deck in engine.DECKS else None
    check("cards per suit, with clubs the goal", (deck, 1), (deck if goal is not None else None, goal), src + " DECKS, DECK_GOAL")
    check("size of the suit that names the goal colour", int(find(r"colour as the (\d+)-card suit")),
          *{d[engine.PARTNER[g]] for d, g in zip(engine.DECKS, engine.DECK_GOAL)}, src + " DECKS, PARTNER")
    check("dollars per goal card", int(find(r"pays \\\$(\d+) a card")), engine.CARD_VALUE, src + " CARD_VALUE")
    check("pot in dollars", int(find(r"the \\\$(\d+) pot")), engine.POT, src + " POT")
    check("players", WORDS[find(r"In Figgie, (\w+) players")], engine.Config().n_players, src + " Config.n_players")
    lo, hi, k = constant("scripts/t5894_ladder.py", "BNECK")["raw_bneck16_pool"]
    src = "scripts/t5894_ladder.py BNECK  (the code the runs used)"
    check("Concatenated, raw numbers", int(find(r"\{(\d+) raw numbers\}", boxes)), hi - lo, src)
    check("Compressed, learned numbers", int(find(r"\{(\d+) learned numbers\}", boxes)), k, src)

    # ----- follow-up section, from each study's saved result file
    def saved(path):
        return json.loads((ROOT / path).read_text())

    a = saved("results/t7607/scores.json")["scores"]["A"]["primary"]
    check("Low over standard clip, $/game [95%]", find(r"\+\\\$(\d+\.\d+) per game \[(\d+\.\d+), (\d+\.\d+)\]"),
          tuple(f"{a[k]:.2f}" for k in ("mean", "ci_lo", "ci_hi")), "results/t7607/scores.json A.primary")
    trials = (ROOT / "assignments/final/figures/hyperparam_trials.csv").read_text().splitlines()[1:]
    check("Search trials", int(find(r"(\d+) search trials")), sum(t.split(",")[0] != "controlled" for t in trials),
          "assignments/final/figures/hyperparam_trials.csv (rows that are not controlled runs)")
    g = saved("results/t7766/summary.json")["primary"]
    check("Gated head, matched $ [95%]", find(r"gains \\\$(\d+\.\d+) \[(\d+\.\d+), (\d+\.\d+)\]"),
          (f"{g['P1']['mean']:.2f}", f"{g['P1']['ci95'][0]:.2f}", f"{g['P1']['ci95'][1]:.2f}"), "results/t7766/summary.json P1")
    check("Gated head, legacy loss $ [95%]", find(r"loses \\\$(\d+\.\d+) \[(\d+\.\d+), (\d+\.\d+)\]"),
          (f"{-g['P2']['mean']:.2f}", f"{-g['P2']['ci95'][1]:.2f}", f"{-g['P2']['ci95'][0]:.2f}"), "results/t7766/summary.json P2")
    rows = saved("results/t7768/summary.json")["manipulation"]["rows"]
    real = [v["obs"] for k, v in rows.items() if "shuf" not in k]
    check("World model runs passing the learning check", tuple(map(int, find(r"only (\d+) of (\d+) runs"))),
          (sum(x > 0.05 for x in real), len(real)), "results/t7768/summary.json manipulation (threshold 0.05)")
    long = json.loads(git("show", f"{LONG}:results/t7767/interim.json"))["primary"]
    check("Oracle gains from 1,000 to 3,000 updates on all three tables (interval above 0)", True,
          all(long[f"oracle_{t}"]["ci"][0] > 0 for t in ("Matched", "Legacy", "Unseen")), f"{LONG} results/t7767/interim.json")

    for what, printed, got, source, ok in out:
        print(f"{'match   ' if ok else 'MISMATCH'}  {what:<62} poster {printed!s:<24} recomputed {got!s:<24} {source}")
    bad = sum(not o[-1] for o in out)
    print(f"\n{len(out)} checks, {len(out) - bad} match, {bad} mismatch. Every source file was found.")
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
