"""python -m figgie.c_engine.build  -> compile the C engine to _figgie.so next to the sources."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = [HERE / n for n in ("engine.c", "bots.c", "env.c")]
LIB = HERE / "_figgie.so"
# -ffp-contract=off keeps every float operation rounded as CPython rounds it (no fused multiply-add).
CFLAGS = ["-O3", "-march=native", "-ffp-contract=off", "-fPIC", "-shared", "-fopenmp", "-std=gnu11",
          "-Wall", "-Wextra", "-Werror"]


def build(force: bool = False) -> Path:
    deps = SOURCES + [HERE / "figgie.h", Path(__file__)]
    if not force and LIB.exists() and LIB.stat().st_mtime >= max(p.stat().st_mtime for p in deps):
        return LIB
    tmp = LIB.with_suffix(f".{os.getpid()}.tmp")     # atomic replace: parallel importers never see half a file
    subprocess.run([os.environ.get("CC", "gcc"), *CFLAGS, "-o", str(tmp), *map(str, SOURCES), "-lm"], check=True)
    os.replace(tmp, LIB)
    return LIB


if __name__ == "__main__":
    print(build(force=True))
