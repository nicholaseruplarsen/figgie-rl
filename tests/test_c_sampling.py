import subprocess
from pathlib import Path

import numpy as np
import pytest

from figgie.c_engine.sampling import load_sampler


@pytest.fixture(scope="module")
def choose(tmp_path_factory):
    lib = tmp_path_factory.mktemp("sampling") / "sample.so"
    src = Path(__file__).resolve().parents[1] / "figgie/c_engine/sample.c"
    subprocess.run(["gcc", "-O3", "-shared", "-fPIC", "-Wall", "-Werror",
                    str(src), "-o", str(lib)], check=True)
    return load_sampler(lib)


def test_policy_batch(choose):
    rng = np.random.default_rng(42)
    w = rng.random((8192, 257), dtype=np.float32)
    mask = rng.random(w.shape) < 0.3
    mask[:, 0] = True
    u = rng.random(len(w))
    cdf = np.cumsum(w * mask, axis=1, dtype=np.float64)
    expected = (cdf <= (u * cdf[:, -1])[:, None]).sum(axis=1)
    np.testing.assert_array_equal(choose(w, mask, u), expected)


def test_boundaries(choose):
    w = np.array([[0, 1, np.nan, 1, 0]] * 3, np.float32)
    m = np.isfinite(w)
    u = np.array([0, .5, np.nextafter(1., 0.)])
    np.testing.assert_array_equal(choose(w, m, u), [1, 3, 3])
    with pytest.raises(ValueError, match="dimensions"):
        choose(w, m[:1], u)
    m[1] = False
    with pytest.raises(ValueError, match="row 1"):
        choose(w, m, u)


@pytest.mark.parametrize("weight,draw", [(0, 0), (-1, 0), (np.nan, 0), (1, 1), (1, -1)])
def test_invalid(choose, weight, draw):
    with pytest.raises(ValueError, match="row 0"):
        choose(np.array([[weight]], np.float32), np.ones((1, 1), bool), np.array([draw], float))
