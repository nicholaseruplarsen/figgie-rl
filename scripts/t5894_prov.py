"""T-5894 run provenance (stdlib only, so wsl2 can stamp a sync without torch).

scripts/t5894_sync.sh writes PROVENANCE.json beside the synced code. The ladder runner refuses a run unless that
file names a clean commit that is on a remote and its tree hash matches the code on disk."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CODE_GLOBS = ("figgie/**/*.py", "scripts/*.py")


def tree_hash(root):
    """sha256 over the code files that runs import, by relative path (pure apart from reading them)."""
    h = hashlib.sha256()
    for f in sorted({p for g in CODE_GLOBS for p in Path(root).glob(g)}):
        h.update(str(f.relative_to(root)).encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def provenance_problem(prov, actual_hash):
    """Why a run must not start, or None (pure). prov is PROVENANCE.json, written by t5894_sync.sh on wsl2."""
    if prov is None:
        return "no PROVENANCE.json: sync with scripts/t5894_sync.sh"
    if not prov.get("commit") or prov["commit"] == "unknown":
        return "unknown commit"
    if prov.get("dirty"):
        return f"commit {prov['commit']} was synced from a dirty tree"
    if not prov.get("on_remote"):
        return f"commit {prov['commit']} is not pushed"
    if prov.get("tree_hash") != actual_hash:
        return "code on disk differs from the synced commit"
    return None


def provenance():
    f = ROOT / "PROVENANCE.json"
    return json.loads(f.read_text()) if f.exists() else None



if __name__ == "__main__":
    print(tree_hash(ROOT))
