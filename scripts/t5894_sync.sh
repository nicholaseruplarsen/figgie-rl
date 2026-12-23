#!/usr/bin/env bash
# T-5894: ship exactly the pushed HEAD to the course server and stamp PROVENANCE.json.
# Refuses a dirty tree or a commit that no remote has. usage: scripts/t5894_sync.sh [host] [dir]
set -euo pipefail
host=${1:-tsinghua-gpu}
dir=${2:-work/nick-t5894}
cd "$(git rev-parse --show-toplevel)"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "refusing: dirty tree" >&2; exit 1; }
sha=$(git rev-parse HEAD)
git fetch -q --all
remote=$(git branch -r --contains "$sha" | grep -v -- '->' | head -1 | tr -d ' ')
[ -n "$remote" ] || { echo "refusing: $sha is on no remote" >&2; exit 1; }
url=$(git remote get-url "${remote%%/*}")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git archive "$sha" figgie scripts tests | tar -x -C "$tmp"
hash=$(python3 "$tmp/scripts/t5894_prov.py")
cat > "$tmp/PROVENANCE.json" <<JSON
{"repo": "figgie-rl", "remote": "${remote%%/*}", "remote_url": "$url", "branch": "${remote#*/}", "commit": "$sha",
 "dirty": false, "on_remote": true, "tree_hash": "$hash", "synced": "$(date -u +%FT%TZ)"}
JSON
rsync -a --delete --exclude __pycache__ "$tmp/figgie/" "$host:$dir/figgie/"
rsync -a --delete --exclude __pycache__ "$tmp/scripts/" "$host:$dir/scripts/"
rsync -a --delete --exclude __pycache__ "$tmp/tests/" "$host:$dir/tests/"
rsync -a "$tmp/PROVENANCE.json" "$host:$dir/PROVENANCE.json"
echo "synced $sha ($remote) tree $hash"
