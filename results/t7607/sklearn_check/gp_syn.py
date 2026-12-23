# synthetic scores only: writes the tuner's proposals so two scikit-learn versions can be compared
import sys, json, math
sys.path.insert(0, "scripts")
import t7607_core as c, sklearn, numpy, scipy, platform
out = []
for seed in list(range(76071, 76076)) + list(range(1, 16)):
    t = c.make_tuner("protein", seed=seed, costs=[8192000.0])
    while len(t.trials) < 12:
        for x in t.ask(2):
            t.tell(x, 10 + 3 * math.sin(1.3 * sum(x["exponents"]) + seed) - 0.2 * x["exponents"][0] ** 2, 8192000)
    out.append([x["exponents"] for x in t.trials])
json.dump(out, open(sys.argv[1], "w"))
print("sklearn", sklearn.__version__, "scipy", scipy.__version__, "numpy", numpy.__version__, "python", platform.python_version())
