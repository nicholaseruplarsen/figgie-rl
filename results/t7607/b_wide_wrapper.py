"""Block B on more than 2 workers: t7607_run.execute_run, unchanged, on a larger pool.

Refuses to start while another Block B runner is alive, or if a run folder is partial
(train.py appends to train_log.jsonl). Never prints profits.
"""
import argparse, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "out/t7607")]
import os, time
import t7607_run as R
from watch5 import runners, table

ap = argparse.ArgumentParser()
ap.add_argument("--workers", type=int, required=True)
ap.add_argument("--check", action="store_true")
a = ap.parse_args()
assert 1 <= a.workers <= 15
out = Path("out/t7607")
specs = [s for s in R.core.part_b_specs() if s["block"] == "B"]
assert len(specs) == 36 and len({s["run_id"] for s in specs}) == 36
todo = [s for s in specs if not R.is_run_complete(s, out / "B" / s["run_id"])]
partial = [s["run_id"] for s in todo if (out / "B" / s["run_id"]).exists()]
others = [p for p in runners(table()) if p != os.getpid()]
print("todo", len(todo), "partial", partial, "other runners", others, flush=True)
if a.check: sys.exit(0)
if partial or others: sys.exit("REFUSED: partial folders or another runner")
rows = R.load_deal_rows()
failed = []
with ThreadPoolExecutor(a.workers) as ex:
    futs = {ex.submit(R.execute_run, s, out, rows): s["run_id"] for s in todo}
    for f in as_completed(futs):
        ts = time.strftime("%FT%TZ", time.gmtime())
        if f.exception() is None:
            print(ts, futs[f], f.result()["status"], f.result().get("wall_s"), flush=True)
        else:
            failed.append(futs[f])
            print(ts, futs[f], "FAILED", type(f.exception()).__name__, flush=True)
print("END B_WIDE failed=%s" % failed, flush=True)
sys.exit(1 if failed else 0)
