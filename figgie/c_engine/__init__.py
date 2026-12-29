"""ctypes wrapper over the C engine. See figgie.h for what each call does.

CFiggieVec  batched, PufferLib-style buffers: one learner vs three C bots, or pure 4-seat self-play.
CEnv        one game, turn by turn, for parity tests and tracing.
"""
from __future__ import annotations

import ctypes as C
import json
import os
from pathlib import Path

import numpy as np

from .build import build

N_PLAYERS, OBS_DIM, N_ACTIONS, SLOT_DIM = 4, 85, 257, 16
EXTERNAL = 0
BOT_KINDS = {"Bayesian": 1, "fig.AdaptiveMM": 2, "FairValue": 3, "MarketMaker": 4, "fb.PotMM": 5,
             "fa.TheHoarder": 6}
STATE_FIELDS = (("deck", ()), ("goal", ()), ("tick", ()), ("rejected", ()), ("n_trades", ()), ("hands", (4, 4)),
                ("hands0", (4, 4)), ("cash", (4,)), ("bids", (4, 4)), ("asks", (4, 4)), ("last_price", (4,)))
_EVOLVED = Path(__file__).resolve().parents[2] / "results/figment_evolved_params.json"
_MM_ORDER = ("base_spread", "risk_aversion", "uncertainty_weight", "signal_weight", "take_edge", "time_pressure")


class _Buffers(C.Structure):
    _fields_ = [(n, C.c_void_p) for n in ("obs", "mask", "reward", "terminal", "truncation", "seat", "goal", "deck",
                                          "final_reward", "profit", "hands")]


def _load():
    # Spinning OpenMP workers collapse throughput on a shared box (8 threads: 2.7k vs 285k steps/s on wsl2).
    os.environ.setdefault("OMP_WAIT_POLICY", "passive")
    lib = C.CDLL(str(build()))
    P, I, D, U = C.c_void_p, C.c_int, C.c_double, C.c_uint64
    for name, res, args in (
        ("fg_env_new", P, []), ("fg_env_free", None, [P]), ("fg_env_config", None, [P, I, I, P, P]),
        ("fg_env_seed", None, [P, U]), ("fg_env_learner", I, [P]), ("env_start_play", None, [P, U, P, P, I]),
        ("env_start_episode", None, [P, P, P]), ("env_peek", I, [P]), ("env_turn", None, [P, I]),
        ("env_advance", I, [P]), ("fg_env_observe", D, [P, I, P, P]), ("fg_env_final_reward", D, [P, I]),
        ("fg_env_slots", None, [P, I, P, P]), ("fg_env_state", None, [P, P]), ("fg_env_orders", I, [P, P]),
        ("fg_env_trades", I, [P, P]), ("fg_env_settle", None, [P, P]),
        ("fg_vec_new", P, [I, P, P, P, P, P, I]), ("fg_vec_free", None, [P]), ("fg_vec_reset", None, [P]),
        ("fg_vec_step", None, [P, P]),
    ):
        f = getattr(lib, name)
        f.restype, f.argtypes = res, args
    return lib


_lib = _load()


def mm_params() -> np.ndarray:
    """fig.AdaptiveMM's evolved parameters, in MMParams order."""
    p = json.loads(_EVOLVED.read_text())["params"]
    return np.array([p[k] for k in _MM_ORDER], np.float64)


def _ptr(a):
    return None if a is None else a.ctypes.data


class CEnv:
    """One game. kinds use BOT_KINDS, or EXTERNAL for a seat the caller acts for."""

    def __init__(self, shaping=(0.5, 0.995, 0.0, 0.1), cancel_on_trade=True, fill_removes_quote=True):
        self._h = _lib.fg_env_new()
        sh, mm = np.array(shaping, np.float64), mm_params()
        _lib.fg_env_config(self._h, cancel_on_trade, fill_removes_quote, _ptr(sh), _ptr(mm))
        self.obs = np.zeros(OBS_DIM, np.float32)
        self.mask = np.zeros(N_ACTIONS, np.bool_)
        self._state = np.zeros(77, np.int32)
        self._buf = np.zeros(16 * 6, np.int32)

    def __del__(self):
        if getattr(self, "_h", None):
            _lib.fg_env_free(self._h)

    def start_play(self, seed, kinds, bot_seeds, deck=None):
        """engine.play(agents, seed=seed, deck=deck)."""
        k, s = np.array(kinds, np.int32), np.array(bot_seeds, np.uint64)
        _lib.env_start_play(self._h, seed, _ptr(k), _ptr(s), -1 if deck is None else deck)

    def seed(self, seed):
        _lib.fg_env_seed(self._h, seed)

    def start_episode(self, opp_kinds=None, opp_seeds=None):
        """FiggieEnv.reset(); opp_kinds None = all four seats external."""
        k = None if opp_kinds is None else np.array(opp_kinds, np.int32)
        s = None if opp_seeds is None else np.array(opp_seeds, np.uint64)
        _lib.env_start_episode(self._h, _ptr(k), _ptr(s))

    def learner(self):
        return _lib.fg_env_learner(self._h)

    def peek(self):
        return _lib.env_peek(self._h)

    def turn(self, action=0):
        _lib.env_turn(self._h, int(action))

    def advance(self):
        return _lib.env_advance(self._h)

    def observe(self, seat):
        """(obs, legal mask, reward for the seat's previous action)."""
        r = _lib.fg_env_observe(self._h, seat, _ptr(self.obs), _ptr(self.mask))
        return self.obs, self.mask, r

    def final_reward(self, seat):
        return _lib.fg_env_final_reward(self._h, seat)

    def slots(self, seat, p_goal):
        """The 16 belief slots (obs[45:57], obs[65:69]) under goal posterior p_goal."""
        p, out = np.array(p_goal, np.float64), np.zeros(SLOT_DIM, np.float32)
        _lib.fg_env_slots(self._h, seat, _ptr(p), _ptr(out))
        return out

    def state(self):
        _lib.fg_env_state(self._h, _ptr(self._state))
        out, i = {}, 0
        for name, shape in STATE_FIELDS:
            n = int(np.prod(shape))
            out[name] = self._state[i:i + n].reshape(shape)
            i += n
        return out

    def orders(self):
        """Primitives sent in the last turn as (kind, suit, price)."""
        n = _lib.fg_env_orders(self._h, _ptr(self._buf))
        return [tuple(map(int, self._buf[3 * i:3 * i + 3])) for i in range(n)]

    def trades(self):
        """Trades of the last turn as (tick, suit, price, buyer, seller, buyer_aggressed)."""
        n = _lib.fg_env_trades(self._h, _ptr(self._buf))
        return [tuple(map(int, self._buf[6 * i:6 * i + 6])) for i in range(n)]

    def settle(self):
        out = np.zeros(N_PLAYERS)
        _lib.fg_env_settle(self._h, _ptr(out))
        return out


class CFiggieVec:
    """num_envs games stepped in one C call; arrays are allocated once and overwritten by every step.

    opponents: three scripted-bot names (the learner takes a random seat), or None for pure self-play, where each
    row is whichever seat acts next and `seat` says which. goal/deck/hands are the ground-truth labels of that row's game.
    Env i is seeded like FiggieEnv(seed=seed + i). Finished games restart inside step(); terminals flags them and
    final_rewards / profits hold all four seats' outcome.
    """

    def __init__(self, num_envs, opponents=None, seed=0, shaping=(0.5, 0.995, 0.0, 0.1), threads=1):
        n = self.num_envs = num_envs
        self.observations = np.zeros((n, OBS_DIM), np.float32)
        self.action_masks = np.zeros((n, N_ACTIONS), np.bool_)
        self.rewards = np.zeros(n, np.float32)
        self.terminals = np.zeros(n, np.bool_)
        self.truncations = np.zeros(n, np.bool_)
        self.seats = np.zeros(n, np.int32)
        self.goals = np.zeros(n, np.int32)
        self.decks = np.zeros(n, np.int32)
        self.final_rewards = np.zeros((n, N_PLAYERS), np.float32)
        self.profits = np.zeros((n, N_PLAYERS), np.float64)
        self.hands = np.zeros((n, N_PLAYERS, 4), np.int32)
        self.actions = np.zeros(n, np.int32)
        arrays = (self.observations, self.action_masks, self.rewards, self.terminals, self.truncations, self.seats,
                  self.goals, self.decks, self.final_rewards, self.profits, self.hands)
        buf = _Buffers(*[_ptr(a) for a in arrays])
        kinds = None if opponents is None else np.array([BOT_KINDS[o] for o in opponents], np.int32)
        seeds = np.arange(seed, seed + n, dtype=np.uint64)
        sh, mm = np.array(shaping, np.float64), mm_params()
        self._h = _lib.fg_vec_new(n, _ptr(kinds), _ptr(seeds), C.byref(buf), _ptr(sh), _ptr(mm), threads)
        if not self._h:
            raise MemoryError("fg_vec_new failed")

    def reset(self):
        _lib.fg_vec_reset(self._h)
        return self.observations, {"action_mask": self.action_masks}

    def step(self, actions=None):
        if actions is not None:
            self.actions[:] = actions
        _lib.fg_vec_step(self._h, _ptr(self.actions))
        return self.observations, self.rewards, self.terminals, self.truncations, {"action_mask": self.action_masks}

    def close(self):
        if getattr(self, "_h", None):
            _lib.fg_vec_free(self._h)
            self._h = None

    __del__ = close
