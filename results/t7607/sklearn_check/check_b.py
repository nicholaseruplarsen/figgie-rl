# Wolfgang's check b): recorded scores are fed back but nothing except match / no match is printed
import sys, json
sys.path.insert(0, "scripts")
import t7607_core as c
base, ok = sys.argv[1], True
for i in range(5):
    s = 76071 + i
    rec = {int(r["id"]): r for r in map(json.loads, open("%s/D_protein_ts%d_s%d.jsonl" % (base, s, 760721 + i))) if r.get("kind") == "tell"}
    cost = [r["cost_steps"] for r in rec.values()][0]
    t = c.make_tuner("protein", seed=s, costs=[float(cost)])
    m = sorted(rec) == [0, 1, 2, 3]
    for _ in range(2):
        for x in t.ask(2):
            r = rec.get(x["id"]); m = m and r is not None and r["exponents"] == x["exponents"] and r["params"] == x["params"]
            t.tell(x, r["score"], r["cost_steps"])
    g = t.ask(2)
    m2 = [x["id"] for x in g] == [4, 5]
    ok = ok and m and m2
    print(s, "recorded rows", "MATCH" if m else "NO MATCH", "| GP step", "runs" if m2 else "BAD")
print("CHECK_B", "PASS" if ok else "FAIL")
