import json, sys, glob, statistics as st
sys.path.insert(0, "scripts")
from clip_core import t_interval
D = [json.load(open(f)) for f in sorted(glob.glob("results/t7833/w1c/eval/*.json"))]
assert [d["seed"] for d in D] == [611, 612, 613, 614, 615]
def ti(v):
    r = t_interval(v); return dict(mean=r["mean"], half=r["half"], p=r["p"], seeds=v)
out = {"exploratory": True, "tables": {}}
for t, name in [("T_clean_rs", "Matched"), ("T_eval", "Legacy"), ("T_unseen_1c", "Unseen")]:
    row = {"profit": ti([st.mean(d["profit"][t]) for d in D])}
    for w in ("all", "late"):
        b = [d["belief"][t][w] for d in D]
        row[w] = {k: ti([x[k] for x in b]) for k in ("confidence", "accuracy", "bit_gap")}
        row[w]["overconfidence"] = ti([x["confidence"] - x["accuracy"] for x in b])
    out["tables"][name] = row
json.dump(out, open("results/t7833/w1c/summary.json", "w"), indent=1)
for n, r in out["tables"].items():
    f = lambda x, s=1: f'{x["mean"]*s:+.3f}±{x["half"]*s:.3f}'
    print(n, "profit", f(r["profit"]), "p=%.3f" % r["profit"]["p"], [round(v, 2) for v in r["profit"]["seeds"]])
    for w in ("late", "all"):
        print("  ", w, {k: f(v) for k, v in r[w].items()})
