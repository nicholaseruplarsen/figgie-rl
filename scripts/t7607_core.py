"""Pure functional core for T-7607 (Figgie PPO clip study).

Zero file I/O, zero subprocesses, zero environment stepping.
All sealed settings, run manifests, tuners, post-update diagnostics, and
statistical scorers live here so they can be tested directly without mocks.
"""
from __future__ import annotations

import itertools
import math
from typing import Any

from deal_blocks import confirm_problem

STUDY_ID = "T-7607"
BC_NONE_SHA256 = "73bab7d4a9cdceb32f3812597d62dc28925aa826307c48ce307aa8557faa07df"
STEPS_PER_UPDATE = 32 * 512  # 16,384

DEAL_OFFSET_ABC = 2200000
DEAL_OFFSET_D_INTERNAL = 2210000
DEAL_OFFSET_D_HELDOUT = 2220000
EVAL_GAMES = 4000

SEALED_E1 = dict(
    arch="none",
    flow=True,
    window=128,
    p_sp=0.3,
    beta=0.5,
    lift_alpha=0.1,
    warmup=50,
    snap_every=20,
    gamma=0.995,
    envs=32,
    steps=512,
    chunk=32,
    accum=4,
    epochs=4,
    opt="adamw",
    procs=2,
    threads=1,
    mp_start="fork",
    bc_sha256=BC_NONE_SHA256,
    games=EVAL_GAMES,
    matchup="vs FV + Bayes + MM",
)

# Exact E1 none-protein-adamw trial 3 (winner, $18.44/game, 500 updates)
TRIAL3_PARAMS = dict(
    clip=0.02812486,
    lr=0.0001086885,
    ent=0.007250354,
    lam=0.9895201,
    vf=1.016596,
    max_grad_norm=0.9221907,
)

# E1 benchmark defaults (ppo_core_space in iig/tune/config.yaml)
PPO_CORE_DEFAULTS = dict(
    learning_rate=2.5e-4,
    ent_coef=0.01,
    clip_coef=0.2,
    gae_lambda=0.95,
    vf_coef=0.5,
    max_grad_norm=0.5,
)
PPO_CORE_KEYS = ["learning_rate", "ent_coef", "clip_coef", "gae_lambda", "vf_coef", "max_grad_norm"]

PART_A_CLIPS = [0.00625, 0.0125, 0.025, 0.05, 0.1, 0.2, 0.4]
PART_A_LRS = [3.5e-5, TRIAL3_PARAMS["lr"], 3.5e-4]
PART_A_PRIMARY_LR = TRIAL3_PARAMS["lr"]
PART_A_PRIMARY_SEEDS = [760701, 760702, 760703, 760704, 760705]
PART_A_OFFCENTER_SEEDS = [760701, 760702, 760703]

PART_B_SEEDS = [760711, 760712, 760713]
PART_B_CONFIGS = [
    dict(cfg_id="protein_top1_t3", tuner="protein", tier="top", e1_id=3, e1_score=18.44, e1_steps=8192000,
         clip=0.02812486, lr=0.0001086885, ent=0.007250354, lam=0.9895201, vf=1.016596, max_grad_norm=0.9221907),
    dict(cfg_id="protein_top2_t13", tuner="protein", tier="top", e1_id=13, e1_score=17.84, e1_steps=16384000,
         clip=0.025, lr=3.125e-5, ent=0.002792044, lam=0.9822037, vf=0.2028294, max_grad_norm=0.8665472),
    dict(cfg_id="protein_top3_t6", tuner="protein", tier="top", e1_id=6, e1_score=17.73, e1_steps=8192000,
         clip=0.025, lr=0.0001059827, ent=0.007077816, lam=0.99375, vf=0.6414418, max_grad_norm=1.938144),
    dict(cfg_id="protein_top4_t18", tuner="protein", tier="top", e1_id=18, e1_score=17.66, e1_steps=8192000,
         clip=0.025, lr=3.125e-5, ent=0.001367591, lam=0.9936486, vf=0.09715413, max_grad_norm=0.5757302),
    dict(cfg_id="protein_mid1_t20", tuner="protein", tier="mid", e1_id=20, e1_score=16.28, e1_steps=32768000,
         clip=0.025, lr=6.107956e-5, ent=0.002125204, lam=0.99375, vf=0.3323016, max_grad_norm=2.101851),
    dict(cfg_id="protein_mid2_t9", tuner="protein", tier="mid", e1_id=9, e1_score=15.82, e1_steps=8192000,
         clip=0.025, lr=4.60082e-5, ent=0.02566174, lam=0.9803766, vf=0.5013835, max_grad_norm=3.202489),
    dict(cfg_id="random_top1_t41", tuner="random", tier="top", e1_id=41, e1_score=16.90, e1_steps=16384000,
         clip=0.8, lr=3.125e-5, ent=0.01, lam=0.9875, vf=0.125, max_grad_norm=0.125),
    dict(cfg_id="random_top2_t27", tuner="random", tier="top", e1_id=27, e1_score=16.48, e1_steps=16384000,
         clip=0.1, lr=0.000125, ent=0.01, lam=0.95, vf=0.125, max_grad_norm=2.0),
    dict(cfg_id="random_top3_t6", tuner="random", tier="top", e1_id=6, e1_score=15.92, e1_steps=16384000,
         clip=0.2, lr=3.125e-5, ent=0.005, lam=0.975, vf=0.25, max_grad_norm=0.0625),
    dict(cfg_id="random_top4_t23", tuner="random", tier="top", e1_id=23, e1_score=15.06, e1_steps=16384000,
         clip=0.2, lr=0.0005, ent=0.00125, lam=0.9, vf=2.0, max_grad_norm=4.0),
    dict(cfg_id="random_mid1_t14", tuner="random", tier="mid", e1_id=14, e1_score=8.27, e1_steps=16384000,
         clip=0.2, lr=0.001, ent=0.02, lam=0.975, vf=2.0, max_grad_norm=0.25),
    dict(cfg_id="random_mid2_t32", tuner="random", tier="mid", e1_id=32, e1_score=8.11, e1_steps=16384000,
         clip=0.2, lr=0.000125, ent=0.0025, lam=0.6, vf=0.25, max_grad_norm=4.0),
]

PART_C_CLIPS = [0.00625, 0.025, 0.2]
PART_C_SEEDS = [760701, 760702, 760703]
RMS_STEP_SCALE = math.sqrt((1.0 - 0.9) / (1.0 + 0.9))  # 0.22941573387056177

PART_D_TUNER_SEEDS = [76071, 76072, 76073, 76074, 76075]
PART_D_TRAIN_SEEDS = [760721, 760722, 760723, 760724, 760725]
PART_D_TRIALS_PER_SWEEP = 12
PART_D_BATCH = 2
PART_D_UPDATES = 500


def _fmt_num(x: float) -> str:
    return f"{x:.6g}".replace(".", "p").replace("-", "m")


def verify_sealed_manifest(
    cfg: dict[str, Any],
    deal_rows: list[dict[str, Any]],
    *,
    study: str = STUDY_ID,
    smoke: bool = False,
) -> list[str]:
    """Assert every sealed E1 setting and reserved deal block before launch (pure)."""
    errors: list[str] = []
    check_keys = [
        "arch", "flow", "window", "p_sp", "beta", "lift_alpha",
        "gamma", "opt", "procs", "threads", "mp_start", "bc_sha256", "matchup",
    ]
    if not smoke:
        check_keys += ["warmup", "snap_every", "envs", "steps", "chunk", "accum", "epochs", "games"]
    for k in check_keys:
        if k not in cfg:
            errors.append(f"missing sealed key: {k}")
        elif cfg[k] != SEALED_E1[k]:
            errors.append(f"sealed mismatch on {k}: got {cfg[k]!r}, expected {SEALED_E1[k]!r}")
    if "adam_beta1" in cfg and cfg["adam_beta1"] not in (0.9, 0.0):
        errors.append(f"unexpected adam_beta1: {cfg['adam_beta1']!r}")
    if not smoke:
        offset = cfg.get("game_offset")
        games = cfg.get("games")
        if offset is None or games is None:
            errors.append("missing game_offset or games")
        else:
            prob = confirm_problem(deal_rows, study, int(offset), int(offset) + int(games) - 1)
            if prob is not None:
                errors.append(f"deal block gate failed: {prob}")
    return errors


def _base_run(
    run_id: str,
    part: str,
    block: str,
    seed: int,
    updates: int,
    clip: float,
    lr: float,
    ent: float,
    lam: float,
    vf: float,
    max_grad_norm: float,
    adam_beta1: float = 0.9,
    log_post_update: bool = True,
    save_at: str = "",
    game_offset: int = DEAL_OFFSET_ABC,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return dict(
        run_id=run_id,
        part=part,
        block=block,
        seed=seed,
        updates=updates,
        clip=clip,
        lr=lr,
        ent=ent,
        lam=lam,
        vf=vf,
        max_grad_norm=max_grad_norm,
        adam_beta1=adam_beta1,
        log_post_update=log_post_update,
        save_at=save_at,
        game_offset=game_offset,
        meta=meta or {},
        **SEALED_E1,
    )


def part_a_specs() -> list[dict[str, Any]]:
    """77 runs: Block A1 (35 primary-row runs) + Block A2 (42 off-center heatmap runs)."""
    out: list[dict[str, Any]] = []
    for lr in PART_A_LRS:
        is_primary = abs(lr - PART_A_PRIMARY_LR) < 1e-12
        block = "A1" if is_primary else "A2"
        seeds = PART_A_PRIMARY_SEEDS if is_primary else PART_A_OFFCENTER_SEEDS
        lr_tag = "lr_t3" if is_primary else f"lr_{_fmt_num(lr)}"
        for clip in PART_A_CLIPS:
            for seed in seeds:
                rid = f"A_{lr_tag}_c{_fmt_num(clip)}_s{seed}"
                out.append(_base_run(
                    run_id=rid,
                    part="A",
                    block=block,
                    seed=seed,
                    updates=500,
                    clip=clip,
                    lr=lr,
                    ent=TRIAL3_PARAMS["ent"],
                    lam=TRIAL3_PARAMS["lam"],
                    vf=TRIAL3_PARAMS["vf"],
                    max_grad_norm=TRIAL3_PARAMS["max_grad_norm"],
                    adam_beta1=0.9,
                    log_post_update=True,
                    meta=dict(lr_tag=lr_tag, is_primary_lr=is_primary),
                ))
    return out


def part_b_specs() -> list[dict[str, Any]]:
    """36 runs: 12 sealed E1 configs x 3 seeds, 1000 updates with 500-update checkpoint."""
    out: list[dict[str, Any]] = []
    for cfg in PART_B_CONFIGS:
        for seed in PART_B_SEEDS:
            rid = f"B_{cfg['cfg_id']}_s{seed}"
            out.append(_base_run(
                run_id=rid,
                part="B",
                block="B",
                seed=seed,
                updates=1000,
                clip=cfg["clip"],
                lr=cfg["lr"],
                ent=cfg["ent"],
                lam=cfg["lam"],
                vf=cfg["vf"],
                max_grad_norm=cfg["max_grad_norm"],
                adam_beta1=0.9,
                log_post_update=False,
                save_at="500",
                meta=dict(config_key=cfg["cfg_id"], tuner=cfg["tuner"], tier=cfg["tier"],
                          e1_id=cfg["e1_id"], e1_score=cfg["e1_score"], e1_steps=cfg["e1_steps"]),
            ))
    return out


def part_c_specs() -> list[dict[str, Any]]:
    """18 new runs: 2 momentum-off controls x 3 clips x 3 seeds (paired with 9 Part A mom_on runs)."""
    out: list[dict[str, Any]] = []
    arms = [
        ("mom_off_same_lr", 0.0, TRIAL3_PARAMS["lr"]),
        ("mom_off_rms_matched", 0.0, TRIAL3_PARAMS["lr"] * RMS_STEP_SCALE),
    ]
    for arm_name, b1, lr in arms:
        for clip in PART_C_CLIPS:
            for seed in PART_C_SEEDS:
                rid = f"C_{arm_name}_c{_fmt_num(clip)}_s{seed}"
                out.append(_base_run(
                    run_id=rid,
                    part="C",
                    block="C",
                    seed=seed,
                    updates=500,
                    clip=clip,
                    lr=lr,
                    ent=TRIAL3_PARAMS["ent"],
                    lam=TRIAL3_PARAMS["lam"],
                    vf=TRIAL3_PARAMS["vf"],
                    max_grad_norm=TRIAL3_PARAMS["max_grad_norm"],
                    adam_beta1=b1,
                    log_post_update=True,
                    meta=dict(arm=arm_name),
                ))
    return out


def part_c_shared_mom_on_ids() -> list[tuple[float, int, str]]:
    """Run IDs in Part A1 that serve as the paired mom_on arm for Part C."""
    return [(clip, seed, f"A_lr_t3_c{_fmt_num(clip)}_s{seed}")
            for clip in PART_C_CLIPS for seed in PART_C_SEEDS]


def part_d_sweep_specs() -> list[dict[str, Any]]:
    """8 sweeps: 4 PROTEIN + 4 Random, equalised 500 updates, 12 trials each, batch 2."""
    out: list[dict[str, Any]] = []
    for tuner in ("protein", "random"):
        for idx, (tseed, trseed) in enumerate(zip(PART_D_TUNER_SEEDS, PART_D_TRAIN_SEEDS)):
            out.append(dict(
                sweep_id=f"D_{tuner}_ts{tseed}_s{trseed}",
                index=idx,
                tuner=tuner,
                tuner_seed=tseed,
                train_seed=trseed,
                updates=PART_D_UPDATES,
                cost_steps=float(PART_D_UPDATES * STEPS_PER_UPDATE),
                n_trials=PART_D_TRIALS_PER_SWEEP,
                batch=PART_D_BATCH,
                internal_game_offset=DEAL_OFFSET_D_INTERNAL,
                heldout_game_offset=DEAL_OFFSET_D_HELDOUT,
                games=EVAL_GAMES,
            ))
    return out


def smoke_specs() -> list[dict[str, Any]]:
    """2 tiny smoke runs verifying train, post-update logging, save-at, and eval."""
    base = dict(SEALED_E1)
    base.update(envs=4, steps=64, chunk=32, accum=1, epochs=2, warmup=1, snap_every=1, games=8)
    s1 = dict(
        base,
        run_id="smoke_mom_on",
        part="smoke",
        block="smoke",
        seed=990001,
        updates=2,
        clip=0.025,
        lr=TRIAL3_PARAMS["lr"],
        ent=TRIAL3_PARAMS["ent"],
        lam=TRIAL3_PARAMS["lam"],
        vf=TRIAL3_PARAMS["vf"],
        max_grad_norm=TRIAL3_PARAMS["max_grad_norm"],
        adam_beta1=0.9,
        log_post_update=True,
        save_at="1",
        game_offset=DEAL_OFFSET_ABC,
        meta=dict(arm="mom_on"),
    )
    s2 = dict(
        s1,
        run_id="smoke_mom_off",
        seed=990002,
        adam_beta1=0.0,
        lr=TRIAL3_PARAMS["lr"] * RMS_STEP_SCALE,
        save_at="",
        meta=dict(arm="mom_off_rms_matched"),
    )
    return [s1, s2]


# ---------------------------------------------------------------------------
# Pure post-update policy movement formula (mirrors figgie/rl/train.py)
# ---------------------------------------------------------------------------

def post_update_metrics_np(
    old_lp_all: Any,
    new_lp_all: Any,
    old_lp_taken: Any,
    new_lp_taken: Any,
    clip: float,
) -> dict[str, float]:
    """Compute exact post-update KL and ratio deviation stats (pure numpy)."""
    import numpy as np

    old_lp_all = np.asarray(old_lp_all, dtype=np.float64)
    new_lp_all = np.asarray(new_lp_all, dtype=np.float64)
    old_lp_taken = np.asarray(old_lp_taken, dtype=np.float64)
    new_lp_taken = np.asarray(new_lp_taken, dtype=np.float64)

    old_p = np.exp(old_lp_all)
    kl_diff = np.where(old_p > 0.0, old_lp_all, 0.0) - np.where(old_p > 0.0, new_lp_all, 0.0)
    kl_step = np.sum(old_p * kl_diff, axis=-1).reshape(-1)
    dev = np.abs(np.exp(new_lp_taken - old_lp_taken) - 1.0).reshape(-1)

    return dict(
        post_kl=float(np.mean(kl_step)),
        post_max_ratio_dev=float(np.max(dev)),
        post_p99_ratio_dev=float(np.quantile(dev, 0.99)),
        post_mean_ratio_dev=float(np.mean(dev)),
        post_overshoot_frac=float(np.mean(dev > clip)),
    )


# ---------------------------------------------------------------------------
# Self-contained pure Tuners matching tsinghua-rl/iig/tune/tuners.py
# ---------------------------------------------------------------------------

class PpoCoreSpace:
    """Exact replica of iig/tune Space for ppo_core_space."""

    def __init__(self, defaults: dict[str, float] | None = None):
        self.keys = list(PPO_CORE_KEYS)
        self.lo, self.hi = -3.0, 3.0
        self.defaults = dict(defaults or PPO_CORE_DEFAULTS)

    def value(self, key: str, exponent: float) -> float:
        d = self.defaults[key]
        if key == "gae_lambda":
            val = 1.0 - (1.0 - d) * (2.0 ** float(exponent))
            if not (0.0 <= val < 1.0):
                raise ValueError(f"gae_lambda={val} out of [0, 1)")
            return float(val)
        return float(d * (2.0 ** float(exponent)))

    def params(self, exponents: Any) -> dict[str, float]:
        return {k: self.value(k, float(e)) for k, e in zip(self.keys, exponents)}


class _BaseTuner:
    def __init__(self, defaults: dict[str, float] | None = None, seed: int = 0, costs: list[float] | None = None):
        import numpy as np

        self.space = PpoCoreSpace(defaults)
        self.rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))
        self.costs = [float(c) for c in costs] if costs else None
        self.trials: list[dict[str, Any]] = []
        self._next = 0

    def _cost(self, j: int) -> float | None:
        return self.costs[j % len(self.costs)] if self.costs else None

    def _make(self, exponents: Any, cost: float | None) -> dict[str, Any]:
        e = [float(x) for x in exponents]
        t = dict(id=self._next, exponents=e, params=self.space.params(e),
                 cost_steps=cost, score=None)
        self._next += 1
        self.trials.append(t)
        return t

    def tell(self, trial: dict[str, Any], score: float | None, cost_steps: float | None = None) -> None:
        trial["score"] = None if score is None else float(score)
        if cost_steps is not None:
            trial["cost_steps"] = float(cost_steps)


class RandomSearchTuner(_BaseTuner):
    """Exact replica of iig/tune RandomSearch (integer uniform on -3..3)."""

    def ask(self, n: int) -> list[dict[str, Any]]:
        lo, hi = int(round(self.space.lo)), int(round(self.space.hi))
        d = len(self.space.keys)
        return [self._make(self.rng.integers(lo, hi + 1, size=d), self._cost(j)) for j in range(n)]


class ProteinTuner(_BaseTuner):
    """Exact replica of iig/tune Protein (GP-UCB with Matern 5/2 + WhiteKernel)."""

    def __init__(
        self,
        defaults: dict[str, float] | None = None,
        seed: int = 0,
        costs: list[float] | None = None,
        n_init: int = 4,
        n_cand: int = 512,
        top: int = 3,
        local_sd: float = 1.0,
        global_share: float = 0.2,
        beta: float = 1.0,
        min_dist: float = 1.0,
    ):
        super().__init__(defaults, seed=seed, costs=costs)
        self.n_init, self.n_cand, self.top = n_init, n_cand, top
        self.local_sd, self.global_share, self.beta = local_sd, global_share, beta
        self.min_dist = float(min_dist)

    def _uniform(self, n: int) -> Any:
        return self.rng.uniform(self.space.lo, self.space.hi, size=(n, len(self.space.keys)))

    def _far(self, e: Any, chosen: list[Any]) -> bool:
        import numpy as np

        return all(float(np.linalg.norm(e - c)) >= self.min_dist for c in chosen)

    def _uniform_far(self, chosen: list[Any], tries: int = 10000) -> Any:
        for _ in range(tries):
            e = self._uniform(1)[0]
            if self._far(e, chosen):
                return e
        return self._uniform(1)[0]

    def ask(self, n: int) -> list[dict[str, Any]]:
        import numpy as np

        scored = [t for t in self.trials if t["score"] is not None]
        if len(scored) < self.n_init:
            out, chosen = [], []
            for j in range(n):
                e = self._uniform_far(chosen)
                chosen.append(e)
                out.append(self._make(e, self._cost(j)))
            return out

        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import Matern, WhiteKernel

        def logc(c: float) -> float:
            return math.log(max(float(c), 2.0))

        X = np.array([t["exponents"] + [logc(t["cost_steps"])] for t in scored], dtype=np.float64)
        y = np.array([t["score"] for t in scored], dtype=np.float64)
        mu, sd = float(y.mean()), float(y.std()) + 1e-9
        yn = (y - mu) / sd
        gp = GaussianProcessRegressor(
            Matern(nu=2.5) + WhiteKernel(),
            normalize_y=False,
            random_state=int(self.rng.integers(2**31)),
        ).fit(X, yn)
        top = sorted(scored, key=lambda t: -t["score"])[: self.top]
        n_glob = int(self.n_cand * self.global_share)
        centres = np.array([top[i]["exponents"] for i in self.rng.integers(len(top), size=self.n_cand - n_glob)])
        local = np.clip(centres + self.rng.normal(0, self.local_sd, size=centres.shape), self.space.lo, self.space.hi)
        cand = np.vstack([local, self._uniform(n_glob)])
        costs = self.costs or [float(np.median([t["cost_steps"] for t in scored]))]
        believer = gp
        Xb, yb = X, yn
        out, chosen = [], []
        for j in range(n):
            c = costs[j % len(costs)]
            Xc = np.hstack([cand, np.full((len(cand), 1), logc(c))])
            m, s = believer.predict(Xc, return_std=True)
            acq = (m + self.beta * s) / (logc(c) if self.costs else 1.0)
            pick = next((int(i) for i in np.argsort(-acq) if self._far(cand[i], chosen)), None)
            e = cand[pick] if pick is not None else self._uniform_far(chosen)
            chosen.append(e)
            out.append(self._make(e, c if self.costs else None))
            x_new = np.append(e, logc(c))[None]
            Xb = np.vstack([Xb, x_new])
            yb = np.append(yb, believer.predict(x_new)[0])
            believer = GaussianProcessRegressor(gp.kernel_, optimizer=None, normalize_y=False).fit(Xb, yb)
        return out


def make_tuner(name: str, seed: int, costs: list[float]) -> _BaseTuner:
    if name == "protein":
        return ProteinTuner(PPO_CORE_DEFAULTS, seed=seed, costs=costs)
    if name == "random":
        return RandomSearchTuner(PPO_CORE_DEFAULTS, seed=seed, costs=costs)
    raise ValueError(f"unknown tuner: {name!r}")


# ---------------------------------------------------------------------------
# Pure statistical primitives (no external deps required)
# ---------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for regularized incomplete beta I_x(a, b) (Lentz)."""
    max_iter = 200
    eps = 3e-12
    fpmin = 1e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_sf(t_abs: float, df: int) -> float:
    """Two-sided p-value for Student's t with df degrees of freedom (pure)."""
    if df <= 0:
        return 1.0
    if t_abs == 0.0:
        return 1.0
    x = df / (df + t_abs * t_abs)
    return min(1.0, max(0.0, _reg_inc_beta(0.5 * df, 0.5, x)))


def student_t_crit(df: int, alpha: float = 0.05) -> float:
    """Two-sided critical value t_{df, 1-alpha/2} via bisection (pure)."""
    lo, hi = 0.0, 100.0
    while student_t_sf(hi, df) > alpha:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if student_t_sf(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def paired_t_ci(diffs: list[float], alpha: float = 0.05) -> dict[str, float]:
    """Mean, SE, two-sided Student-t CI, t-stat, and two-sided p-value."""
    n = len(diffs)
    if n < 2:
        m = float(diffs[0]) if n == 1 else float("nan")
        return dict(n=n, mean=m, sd=float("nan"), se=float("nan"),
                    ci_lo=float("nan"), ci_hi=float("nan"), t=0.0, p=1.0)
    mean = sum(diffs) / n
    var = sum((x - mean) ** 2 for x in diffs) / (n - 1)
    sd = math.sqrt(var)
    se = sd / math.sqrt(n)
    t_crit = student_t_crit(n - 1, alpha)
    if se == 0.0:
        t_stat = 0.0 if mean == 0.0 else math.copysign(float("inf"), mean)
        p_val = 1.0 if mean == 0.0 else 0.0
    else:
        t_stat = mean / se
        p_val = student_t_sf(abs(t_stat), n - 1)
    return dict(
        n=n,
        mean=mean,
        sd=sd,
        se=se,
        ci_lo=mean - t_crit * se,
        ci_hi=mean + t_crit * se,
        t=t_stat,
        p=p_val,
    )


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson binomial CI (pure)."""
    def binom_cdf_le(kk: int, p: float) -> float:
        return sum(math.comb(n, i) * (p ** i) * ((1.0 - p) ** (n - i)) for i in range(kk + 1))

    if k <= 0:
        lo = 0.0
    else:
        a, b = 0.0, 1.0
        for _ in range(80):
            m = 0.5 * (a + b)
            # P(X >= k) = 1 - P(X <= k-1)
            if 1.0 - binom_cdf_le(k - 1, m) < alpha / 2.0:
                a = m
            else:
                b = m
        lo = 0.5 * (a + b)
    if k >= n:
        hi = 1.0
    else:
        a, b = 0.0, 1.0
        for _ in range(80):
            m = 0.5 * (a + b)
            if binom_cdf_le(k, m) > alpha / 2.0:
                a = m
            else:
                b = m
        hi = 0.5 * (a + b)
    return (lo, hi)


def exact_mann_whitney_u(x: list[float], y: list[float]) -> dict[str, float]:
    """Exact two-sided permutation Mann-Whitney U test (pure, exact for small n)."""
    nx, ny = len(x), len(y)
    combined = list(x) + list(y)
    # Assign average ranks (1-based)
    order = sorted(range(len(combined)), key=lambda i: combined[i])
    ranks = [0.0] * len(combined)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and combined[order[j + 1]] == combined[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1

    obs_r = sum(ranks[:nx])
    obs_u = obs_r - nx * (nx + 1) / 2.0
    exp_u = nx * ny / 2.0
    obs_dist = abs(obs_u - exp_u)

    total = 0
    extreme = 0
    for comb in itertools.combinations(range(len(combined)), nx):
        u = sum(ranks[idx] for idx in comb) - nx * (nx + 1) / 2.0
        total += 1
        if abs(u - exp_u) >= obs_dist - 1e-12:
            extreme += 1
    return dict(u=obs_u, nx=nx, ny=ny, p=extreme / total)


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values (pure)."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, max(running_max, p * (m - rank)))
        running_max = val
        adj[k] = val
    return adj


# ---------------------------------------------------------------------------
# Sealed scorers for Parts A, B, C, D
# ---------------------------------------------------------------------------

def score_part_a(runs: list[dict[str, Any]], p_adj: float | None = None, margin: float = 1.50) -> dict[str, Any]:
    """Score Part A by the sealed preregistration rules."""
    # Group by (lr, clip, seed) -> profit
    by_lr_clip: dict[tuple[float, float], dict[int, float]] = {}
    for r in runs:
        by_lr_clip.setdefault((float(r["lr"]), float(r["clip"])), {})[int(r["seed"])] = float(r["profit"])

    # Primary row contrasts
    low_clips = [0.00625, 0.0125, 0.025]
    std_clips = [0.2, 0.4]
    diffs: list[float] = []
    pair_025_02: list[float] = []
    for s in PART_A_PRIMARY_SEEDS:
        if all(s in by_lr_clip.get((PART_A_PRIMARY_LR, c), {}) for c in low_clips + std_clips):
            low_m = sum(by_lr_clip[(PART_A_PRIMARY_LR, c)][s] for c in low_clips) / len(low_clips)
            std_m = sum(by_lr_clip[(PART_A_PRIMARY_LR, c)][s] for c in std_clips) / len(std_clips)
            diffs.append(low_m - std_m)
            pair_025_02.append(
                by_lr_clip[(PART_A_PRIMARY_LR, 0.025)][s] - by_lr_clip[(PART_A_PRIMARY_LR, 0.2)][s]
            )

    primary = paired_t_ci(diffs)
    secondary_025_02 = paired_t_ci(pair_025_02)
    p_use = primary["p"] if p_adj is None else p_adj

    if primary["n"] < 2 or math.isnan(primary["ci_lo"]):
        verdict = "unresolved"
    elif p_use < 0.05 and primary["mean"] > 0.0 and primary["ci_lo"] > 0.0:
        verdict = "discovery"
    elif primary["ci_hi"] < margin:
        verdict = "artefact"
    else:
        verdict = "unresolved"

    curve = []
    for c in PART_A_CLIPS:
        vals = list(by_lr_clip.get((PART_A_PRIMARY_LR, c), {}).values())
        st = paired_t_ci(vals) if len(vals) >= 2 else dict(n=len(vals), mean=vals[0] if vals else float("nan"), ci_lo=float("nan"), ci_hi=float("nan"))
        curve.append(dict(clip=c, **st))

    heatmap = []
    for lr in PART_A_LRS:
        row = []
        for c in PART_A_CLIPS:
            vals = list(by_lr_clip.get((lr, c), {}).values())
            row.append(sum(vals) / len(vals) if vals else float("nan"))
        heatmap.append(dict(lr=lr, means=row))

    valid_curve = [pt for pt in curve if not math.isnan(pt["mean"])]
    peak_pt = max(valid_curve, key=lambda pt: pt["mean"]) if valid_curve else None
    default_pt = next((pt for pt in valid_curve if abs(pt["clip"] - 0.2) < 1e-9), None)
    interior_peak = dict(
        peak_clip=peak_pt["clip"] if peak_pt else None,
        peak_mean=peak_pt["mean"] if peak_pt else float("nan"),
        peak_minus_default=(peak_pt["mean"] - default_pt["mean"]) if (peak_pt and default_pt) else float("nan"),
    )

    return dict(
        part="A",
        primary=primary,
        p_adj=p_use,
        margin=margin,
        verdict=verdict,
        secondary_025_vs_02=secondary_025_02,
        interior_peak=interior_peak,
        curve=curve,
        heatmap=heatmap,
    )


def score_part_b(runs: list[dict[str, Any]], p_adj: float | None = None, margin: float = 1.50) -> dict[str, Any]:
    """Score Part B at equal 500 updates (primary) and equal 1000 updates (secondary)."""
    def _eval_at(score_key: str) -> dict[str, Any]:
        by_cfg: dict[str, dict[int, float]] = {}
        for r in runs:
            if score_key in r and r[score_key] is not None:
                by_cfg.setdefault(r["config_key"], {})[int(r["seed"])] = float(r[score_key])
        p_top = [c["cfg_id"] for c in PART_B_CONFIGS if c["tuner"] == "protein" and c["tier"] == "top"]
        r_top = [c["cfg_id"] for c in PART_B_CONFIGS if c["tuner"] == "random" and c["tier"] == "top"]
        diffs = []
        for s in PART_B_SEEDS:
            if all(s in by_cfg.get(k, {}) for k in p_top + r_top):
                pm = sum(by_cfg[k][s] for k in p_top) / len(p_top)
                rm = sum(by_cfg[k][s] for k in r_top) / len(r_top)
                diffs.append(pm - rm)
        contrast = paired_t_ci(diffs)
        per_config = []
        for cfg in PART_B_CONFIGS:
            vals = list(by_cfg.get(cfg["cfg_id"], {}).values())
            st = paired_t_ci(vals)
            shrink = (cfg["e1_score"] - st["mean"]) if not math.isnan(st["mean"]) else float("nan")
            per_config.append(dict(config_key=cfg["cfg_id"], tuner=cfg["tuner"], tier=cfg["tier"],
                                   e1_score=cfg["e1_score"], e1_steps=cfg["e1_steps"],
                                   clip=cfg["clip"], retest=st, shrinkage=shrink))
        group_shrink = {}
        for tuner in ("protein", "random"):
            for tier in ("top", "mid"):
                xs = [c["shrinkage"] for c in per_config if c["tuner"] == tuner and c["tier"] == tier and not math.isnan(c["shrinkage"])]
                group_shrink[f"{tuner}_{tier}"] = sum(xs) / len(xs) if xs else float("nan")
        return dict(contrast=contrast, per_config=per_config, group_shrinkage=group_shrink)

    at_500 = _eval_at("profit_u500")
    at_1000 = _eval_at("profit_u1000")
    primary = at_500["contrast"]
    p_use = primary["p"] if p_adj is None else p_adj

    e1_gap = (
        sum(c["e1_score"] for c in PART_B_CONFIGS if c["tuner"] == "protein" and c["tier"] == "top") / 4.0
        - sum(c["e1_score"] for c in PART_B_CONFIGS if c["tuner"] == "random" and c["tier"] == "top") / 4.0
    )
    gs = at_500["group_shrinkage"]
    excess_shrink = (
        (gs.get("protein_top", float("nan")) - gs.get("protein_mid", float("nan")))
        if not math.isnan(gs.get("protein_top", float("nan"))) and not math.isnan(gs.get("protein_mid", float("nan")))
        else float("nan")
    )

    if primary["n"] < 2 or math.isnan(primary["ci_lo"]):
        verdict = "unresolved"
    elif p_use < 0.05 and primary["ci_lo"] > 0.0:
        verdict = "discovery"
    elif primary["ci_hi"] < margin or (not math.isnan(excess_shrink) and excess_shrink > e1_gap):
        verdict = "artefact"
    else:
        verdict = "unresolved"

    return dict(
        part="B",
        primary=primary,
        p_adj=p_use,
        margin=margin,
        e1_top4_gap=e1_gap,
        verdict=verdict,
        at_500=at_500,
        at_1000=at_1000,
    )


def score_part_c(runs: list[dict[str, Any]], p_adj: float | None = None) -> dict[str, Any]:
    """Score Part C momentum-bypass mechanism via intersection-union test on log post_kl."""
    by_cell: dict[tuple[str, float], dict[int, dict[str, float]]] = {}
    for r in runs:
        by_cell.setdefault((str(r["arm"]), float(r["clip"])), {})[int(r["seed"])] = r

    low_clips = [0.00625, 0.025]
    log_ratios_same: list[float] = []
    log_ratios_rms: list[float] = []
    overshoot_on: list[float] = []
    for s in PART_C_SEEDS:
        if all(s in by_cell.get((arm, c), {}) for arm in ("mom_on", "mom_off_same_lr", "mom_off_rms_matched") for c in low_clips):
            kl_on = sum(by_cell[("mom_on", c)][s]["post_kl"] for c in low_clips) / len(low_clips)
            kl_same = sum(by_cell[("mom_off_same_lr", c)][s]["post_kl"] for c in low_clips) / len(low_clips)
            kl_rms = sum(by_cell[("mom_off_rms_matched", c)][s]["post_kl"] for c in low_clips) / len(low_clips)
            log_ratios_same.append(math.log(max(kl_on, 1e-12) / max(kl_same, 1e-12)))
            log_ratios_rms.append(math.log(max(kl_on, 1e-12) / max(kl_rms, 1e-12)))
            overshoot_on.append(
                sum(by_cell[("mom_on", c)][s]["post_p99_ratio_dev"] / c for c in low_clips) / len(low_clips)
            )

    vs_same = paired_t_ci(log_ratios_same)
    vs_rms = paired_t_ci(log_ratios_rms)
    iut_p = max(vs_same["p"], vs_rms["p"])
    p_use = iut_p if p_adj is None else p_adj
    mean_overshoot = sum(overshoot_on) / len(overshoot_on) if overshoot_on else float("nan")
    thresh = math.log(1.2)

    if vs_same["n"] < 2 or vs_rms["n"] < 2 or math.isnan(vs_same["ci_lo"]):
        verdict = "unresolved"
    elif p_use < 0.05 and vs_same["mean"] > 0.0 and vs_rms["mean"] > 0.0 and mean_overshoot > 2.0:
        verdict = "confirmed"
    elif vs_same["ci_hi"] <= thresh and vs_rms["ci_hi"] <= thresh:
        verdict = "refuted"
    else:
        verdict = "unresolved"

    return dict(
        part="C",
        primary=dict(p=iut_p, vs_same_lr=vs_same, vs_rms_matched=vs_rms, mean_overshoot_ratio=mean_overshoot),
        p_adj=p_use,
        verdict=verdict,
    )


def score_part_d(sweeps: list[dict[str, Any]], p_adj: float | None = None) -> dict[str, Any]:
    """Score Part D PROTEIN vs Random tuner-seed replication."""
    prot = [s for s in sweeps if s["tuner"] == "protein"]
    rand = [s for s in sweeps if s["tuner"] == "random"]
    p_log_clips = [math.log2(float(s["winner_clip"])) for s in prot]
    r_log_clips = [math.log2(float(s["winner_clip"])) for s in rand]
    mwu = exact_mann_whitney_u(p_log_clips, r_log_clips) if prot and rand else dict(u=float("nan"), p=1.0, nx=len(prot), ny=len(rand))
    p_low = sum(1 for s in prot if float(s["winner_clip"]) <= 0.05)
    r_low = sum(1 for s in rand if float(s["winner_clip"]) <= 0.05)
    p_ci = clopper_pearson_ci(p_low, len(prot)) if prot else (0.0, 1.0)
    r_ci = clopper_pearson_ci(r_low, len(rand)) if rand else (0.0, 1.0)

    def _median(xs: list[float]) -> float:
        if not xs:
            return float("nan")
        ys = sorted(xs)
        m = len(ys)
        return ys[m // 2] if m % 2 == 1 else 0.5 * (ys[m // 2 - 1] + ys[m // 2])

    prot_med_clip = _median([float(s["winner_clip"]) for s in prot])
    rand_med_clip = _median([float(s["winner_clip"]) for s in rand])
    p_use = mwu["p"] if p_adj is None else p_adj

    # Held-out winner profit paired by train_seed
    p_by_seed = {int(s["train_seed"]): float(s["heldout_profit"]) for s in prot if "heldout_profit" in s}
    r_by_seed = {int(s["train_seed"]): float(s["heldout_profit"]) for s in rand if "heldout_profit" in s}
    paired_profit_diffs = [p_by_seed[s] - r_by_seed[s] for s in PART_D_TRAIN_SEEDS if s in p_by_seed and s in r_by_seed]
    heldout_contrast = paired_t_ci(paired_profit_diffs)

    if len(prot) < 5 or len(rand) < 5:
        verdict = "unresolved"
    elif p_use < 0.05 and prot_med_clip <= 0.05 and p_low >= 4:
        verdict = "reproducible_pull"
    elif p_low <= 1 and prot_med_clip > 0.10:
        verdict = "shared_seed_artefact"
    else:
        verdict = "unresolved"

    return dict(
        part="D",
        primary=mwu,
        p_adj=p_use,
        protein_low_clip=dict(k=p_low, n=len(prot), ci95=p_ci, median_clip=prot_med_clip),
        random_low_clip=dict(k=r_low, n=len(rand), ci95=r_ci, median_clip=rand_med_clip),
        heldout_profit_diff=heldout_contrast,
        verdict=verdict,
    )


def score_all(
    runs_a: list[dict[str, Any]],
    runs_b: list[dict[str, Any]],
    runs_c: list[dict[str, Any]],
    sweeps_d: list[dict[str, Any]],
) -> dict[str, Any]:
    """Score all four parts with Holm-Bonferroni family-wise adjustment."""
    raw_a = score_part_a(runs_a)
    raw_b = score_part_b(runs_b)
    raw_c = score_part_c(runs_c)
    raw_d = score_part_d(sweeps_d)
    raw_p = dict(
        A=raw_a["primary"]["p"],
        B=raw_b["primary"]["p"],
        C=raw_c["primary"]["p"],
        D=raw_d["primary"]["p"],
    )
    adj_p = holm_bonferroni(raw_p)
    return dict(
        raw_p=raw_p,
        holm_p=adj_p,
        A=score_part_a(runs_a, p_adj=adj_p["A"]),
        B=score_part_b(runs_b, p_adj=adj_p["B"]),
        C=score_part_c(runs_c, p_adj=adj_p["C"]),
        D=score_part_d(sweeps_d, p_adj=adj_p["D"]),
    )
