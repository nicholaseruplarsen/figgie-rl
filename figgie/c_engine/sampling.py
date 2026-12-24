"""Batched categorical sampling from nonnegative policy weights on CPU."""
import ctypes as ct
from pathlib import Path

import numpy as np


def load_sampler(library):
    sample = ct.CDLL(str(Path(library).resolve())).sample_masked

    def array(dtype, ndim):
        return np.ctypeslib.ndpointer(dtype, ndim=ndim, flags=("C_CONTIGUOUS", "ALIGNED"))

    sample.argtypes = [ct.c_size_t, ct.c_size_t, array(np.float32, 2),
                       array(np.bool_, 2), array(np.float64, 1), array(np.int32, 1)]
    sample.restype = ct.c_size_t

    def choose(weights, mask, draws):
        rows, width = weights.shape
        if mask.shape != weights.shape or draws.shape != (rows,) or width > 2**31 - 1:
            raise ValueError("incompatible batch dimensions")
        actions = np.empty(rows, dtype=np.int32)
        bad = sample(rows, width, weights, mask, draws, actions)
        if bad != rows:
            raise ValueError(f"invalid weights, mask or draw in row {bad}")
        return actions

    return choose
