"""Confirmatory Neon-E1 evaluator: Value-of-Information Scaling Law & Belief-to-Action Chasm.

Disjoint seed blocks (strictly separate from pilot 190k and main's 50k-70k / 100k-103k):
  - Encoder train/val recordings: 200_000..209_999 (10,000 games per table, 90/10 split)
  - Open-loop info-curve test:    210_000..212_999 (3,000 games per table)
  - 2D VoI surface (CRN):         220_000..221_999 (2,000 paired deals per table)
  - Plug-in + closed-loop + H_priced_in (CRN): 220_000..222_999 (3,000 paired deals per table)

Tests rival mechanisms:
  H1 (H_info):      Convex VoI ceiling V(I, t_rev) = V0 * (I/2)^gamma * (1 - t/240)^delta
  H2 (H_align):     End-tick-only supervision (train_encoder.py:69) + T_probe vs T_eval table shift
  H3 (H_interface): Calibrated 4-d / generalized DiSilvio valuation slots vs raw 128-d hidden state
  H4 (H_shift):     Closed-loop policy covariate shift (open-loop vs live acc/MI; full-85-d vs opp-only)
  H_priced_in:      Real matched-table flow profit vs private-channel VoI trajectory integral
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import shutil
import socket
import sys
import time
import uuid
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from figgie.agents.registry import make as make_agent  # noqa: E402
from figgie.belief import goal_posterior  # noqa: E402
from figgie.engine import play  # noqa: E402
from figgie.rl.features import FLOW_DIM, FlowFeaturizer  # noqa: E402
from figgie.rl.neon_belief import (  # noqa: E402
    CHECK_TICKS,
    OPP_ONLY_MASK,
    TABLES,
    CardCountProvider,
    FlowGRUProvider,
    NoisyChannelProvider,
    load_ppo_cached,
    play_one_crn,
    score_belief_log,
)
from figgie.actions import decode, legal_mask  # noqa: E402

ACTORS = ["Bayesian", "AdaptiveMM", "PPOv2"]
VOI_TABLES = ["T_eval", "T_heldout"]
ALL_TABLES = ["T_eval", "T_probe", "T_heldout"]

# 4x4 interior fit grid + 4 out-of-grid holdout points + I=0 placebo baseline
VOI_FIT_MIS = [0.25, 0.65, 1.15, 2.0]
VOI_FIT_TREVS = [0, 60, 120, 180]
VOI_HOLDOUT = [
    (1.62, 0),
    (1.62, 90),
    (0.45, 40),
    (2.0, 210),
]


# ---------------------------------------------------------------------------
# Part A: Recording & supervised flow encoders
# ---------------------------------------------------------------------------
class _FlowRecorderAgent:
    """Runs committed 69-d PPO-v2 while recording the full 85-d FlowFeaturizer trajectory."""

    def __init__(self, net):
        self.net = net
        self.xs = []
        self.hand0 = None

    def reset(self, obs):
        self.feat = FlowFeaturizer(obs)
        self.h = self.net.init_state(1)
        self.xs = []
        self.hand0 = tuple(obs.initial_hand)

    @torch.no_grad()
    def act(self, obs):
        x85 = self.feat(obs)
        self.xs.append(x85)
        x69 = torch.from_numpy(x85[:69]).unsqueeze(0)
        m = torch.from_numpy(legal_mask(obs)).unsqueeze(0)
        logits, _, self.h = self.net.step(x69, self.h, m)
        return decode(int(logits.argmax(-1)))


class _SimpleRSRun:
    """Pure-stdlib rsrun/1 directory writer so compute-01 jobs never lose tracking if rsrun isn't installed."""

    def __init__(self, project, name, config, out_dir: Path, *, predictions=None, seed=None, tags=None, links=None, ticket=None):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "artifacts").mkdir(exist_ok=True)
        self.run_id = uuid.uuid4().hex[:16]
        self._t0 = time.time()
        code = {"repo": "figgie-rl", "commit": "unknown", "dirty": False, "on_remote": False}
        prov_f = ROOT / "PROVENANCE.json"
        if prov_f.exists():
            code = json.loads(prov_f.read_text())
        else:
            from provenance import provenance as _prov
            p = _prov(script="scripts/neon_e1_voi.py")
            code = {
                "repo": "figgie-rl",
                "remote": "origin",
                "remote_url": "https://github.com/nicholaseruplarsen/figgie-rl.git",
                "commit": p["code_commit"],
                "branch": "neon-figgie",
                "dirty": bool(p["dirty"]),
                "on_remote": False,
            }
        from tracker_hygiene import check_commit
        # New research runs must name a real commit (T-7568). Exploratory runs keep going with a warning.
        warn = check_commit(code, exploratory=os.environ.get("COMPUTE_EXPLORATORY") == "1")
        if warn:
            code = {**code, "commit_warnings": warn}
        self.meta = {
            "schema": "rsrun/1",
            "run_id": self.run_id,
            "project": project,
            "name": name,
            "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "status": "running",
            "backfill": False,
            "ticket": ticket,
            "experiment": None,
            "kind": None,
            "code": code,
            "env": {"python": sys.version.split()[0], "platform": platform.platform(), "machine": socket.gethostname()},
            "data": {},
            "evaluator": None,
            "seed": seed,
            "predictions": list(predictions or []),
            "config": dict(config or {}),
            "summary": {},
            "artifacts": [],
            "links": {k: str(v) for k, v in (links or {}).items() if v},
            "tags": {k: str(v) for k, v in (tags or {}).items() if v is not None},
        }
        self._fp = open(self.dir / "metrics.jsonl", "a")
        self._write()

    def _write(self):
        tmp = self.dir / "run.json.tmp"
        tmp.write_text(json.dumps(self.meta, indent=1, default=str) + "\n")
        tmp.replace(self.dir / "run.json")

    def log(self, values: dict, step: int | None = None):
        row = {"step": step, "t": round(time.time() - self._t0, 3)}
        for k, v in values.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v):
                row[k] = float(v)
        self._fp.write(json.dumps(row) + "\n")
        self._fp.flush()

    def artifact(self, path: str | Path, name: str | None = None):
        src = Path(path)
        dst = self.dir / "artifacts" / (name or src.name)
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        sha = hashlib.sha256(dst.read_bytes()).hexdigest()
        self.meta["artifacts"].append({"path": str(dst.relative_to(self.dir)), "sha256": sha, "bytes": dst.stat().st_size})
        self._write()

    def finish(self, summary: dict | None = None, status: str = "finished"):
        self.meta["summary"] = {**self.meta["summary"], **(summary or {})}
        self.meta["status"] = status
        self.meta["ended"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.meta["wall_s"] = round(time.time() - self._t0, 1)
        self._fp.close()
        self._write()


def _init_rsrun(project, name, config, out_dir: Path, **kw):
    if os.environ.get("FIGGIE_RSRUN") != "1":
        return None
    try:
        if Path("/home/nicholas/trackinizer-platform/packages/rsrun").exists():
            sys.path.insert(0, "/home/nicholas/trackinizer-platform/packages/rsrun")
        import rsrun

        return rsrun.init(project, name, config=config, out=out_dir, repo=str(ROOT), **kw)
    except Exception:
        return _SimpleRSRun(project, name, config, out_dir, **kw)


def _record_chunk(job):
    table_name, ckpt, deal_seeds = job
    torch.set_num_threads(1)
    net = load_ppo_cached(ckpt)
    opp_names = TABLES[table_name]
    out = []
    for g in deal_seeds:
        rot = g % 4
        names = ["EGO"] + opp_names
        seated = names[rot:] + names[:rot]
        ego = _FlowRecorderAgent(net)
        agents = [ego if n == "EGO" else make_agent(n, seed=g * 10 + i) for i, n in enumerate(seated)]
        res = play(agents, seed=1_000_000 + g)
        out.append((g, int(res.game.goal), ego.hand0, np.stack(ego.xs).astype(np.float32)))
    return out


def record_table(table_name: str, ckpt: str, start_seed: int, n_games: int, workers: int) -> tuple[np.ndarray, np.ndarray, list]:
    seeds = list(range(start_seed, start_seed + n_games))
    chunks = [(table_name, ckpt, seeds[w::workers]) for w in range(workers)]
    with Pool(workers) as pool:
        got = sorted((r for c in pool.map(_record_chunk, chunks) for r in c), key=lambda r: r[0])
    X = np.stack([r[3] for r in got])  # [G, 240, 85]
    y = np.array([r[1] for r in got], dtype=np.int64)
    hands0 = [r[2] for r in got]
    return X, y, hands0


def eval_probs_by_tick(probs: np.ndarray, y: np.ndarray, ticks: tuple[int, ...] = CHECK_TICKS) -> dict[str, dict[str, float]]:
    """probs: [G, T, 4] -> per-tick acc (%), ce_bits, mi_bits."""
    out = {}
    idx = np.arange(len(y))
    for t in ticks:
        p = np.clip(probs[:, t, :], 1e-6, 1.0)
        p = p / p.sum(axis=1, keepdims=True)
        acc = float((p.argmax(axis=1) == y).mean()) * 100.0
        ce = float(-np.log2(p[idx, y]).mean())
        out[str(t)] = dict(acc=round(acc, 3), ce_bits=round(ce, 4), mi_bits=round(2.0 - ce, 4))
    return out


def train_flow_gru(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    out_path: Path,
    *,
    every_tick: bool = True,
    opp_only: bool = False,
    residual: bool = True,
    placebo: bool = False,
    hidden: int = 128,
    epochs: int = 25,
    batch_size: int = 128,
    device: str = "cpu",
    rs_parent_dir: Path | None = None,
    kb_post: str = "tsinghua/figgie-neon/e1-voi-and-chasm",
) -> dict:
    torch.manual_seed(0)
    # Exact card-counting log-prior at every tick (stored in X[:, :, 45:49])
    log_p_cc = np.log(np.clip(X[:, :, 45:49], 1e-6, 1.0)).astype(np.float32)
    # For residual placebo: permute flow sequences X across games while preserving true (log_p_cc, y)
    # so the flow input has 0 bits of information about y beyond card-counting.
    if placebo and residual:
        perm_x = np.random.default_rng(0).permutation(len(y))
        X_raw = X[perm_x]
        y_use = y.copy()
    elif placebo:
        X_raw = X
        y_use = np.random.default_rng(0).permutation(y)
    else:
        X_raw = X
        y_use = y.copy()
    X_use = X_raw * OPP_ONLY_MASK[None, None, :] if opp_only else X_raw
    mu = X_use.reshape(-1, FLOW_DIM).mean(axis=0).astype(np.float32)
    sd = (X_use.reshape(-1, FLOW_DIM).std(axis=0) + 1e-6).astype(np.float32)
    Xn = ((X_use - mu) / sd).astype(np.float32)

    perm = np.random.default_rng(1).permutation(len(y_use))
    n_val = max(1, len(y_use) // 10)
    va_idx, tr_idx = perm[:n_val], perm[n_val:]

    dev = torch.device(device)
    gru = torch.nn.GRU(FLOW_DIM, hidden, batch_first=True).to(dev)
    head = torch.nn.Linear(hidden, 4).to(dev)
    if residual:
        # Start exactly at card-counting prior (zero residual logits)
        torch.nn.init.zeros_(head.weight)
        torch.nn.init.zeros_(head.bias)
    opt = torch.optim.Adam(list(gru.parameters()) + list(head.parameters()), lr=3e-3, weight_decay=1e-4)

    rs = _init_rsrun(
        "tsinghua/figgie-neon/voi-law",
        f"enc-{name}",
        dict(
            encoder=name,
            every_tick=every_tick,
            opp_only=opp_only,
            residual=residual,
            placebo=placebo,
            hidden=hidden,
            epochs=epochs,
            n_train=len(tr_idx),
            n_val=len(va_idx),
        ),
        rs_parent_dir / f"rsrun_enc_{name}",
        seed=0,
        tags={"rs.title": f"Neon-E1 flow encoder: {name}"},
        links={"post": kb_post},
    ) if rs_parent_dir is not None else None

    Xn_tr = torch.from_numpy(Xn[tr_idx])
    LP_tr = torch.from_numpy(log_p_cc[tr_idx])
    Y_tr = torch.from_numpy(y_use[tr_idx])
    Xn_va = torch.from_numpy(Xn[va_idx]).to(dev)
    LP_va = torch.from_numpy(log_p_cc[va_idx]).to(dev)
    Y_va = torch.from_numpy(y_use[va_idx]).to(dev)

    gen = torch.Generator().manual_seed(0)
    history = []
    best_val = float("inf")
    best_state = None
    if residual:
        with torch.no_grad():
            va_out, _ = gru(Xn_va)
            va_logits = head(va_out) + LP_va
            y_va_exp = Y_va.unsqueeze(1).expand(-1, va_logits.shape[1])
            best_val = float(F.cross_entropy(va_logits.reshape(-1, 4), y_va_exp.reshape(-1)))
            best_state = (
                {k: v.detach().cpu().clone() for k, v in gru.state_dict().items()},
                {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
            )
    best_epoch = 0
    for ep in range(1, epochs + 1):
        gru.train()
        head.train()
        tr_loss_sum = 0.0
        tr_n = 0
        for b in torch.randperm(len(tr_idx), generator=gen).split(batch_size):
            xb = Xn_tr[b].to(dev)
            yb = Y_tr[b].to(dev)
            out, _ = gru(xb)
            if every_tick:
                logits = head(out)  # [B, T, 4]
                if residual:
                    logits = logits + LP_tr[b].to(dev)
                yb_exp = yb.unsqueeze(1).expand(-1, logits.shape[1])
                loss = F.cross_entropy(logits.reshape(-1, 4), yb_exp.reshape(-1))
            else:
                logits_last = head(out[:, -1])
                if residual:
                    logits_last = logits_last + LP_tr[b, -1].to(dev)
                loss = F.cross_entropy(logits_last, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_loss_sum += float(loss.detach()) * len(b)
            tr_n += len(b)

        gru.eval()
        head.eval()
        with torch.no_grad():
            va_out, _ = gru(Xn_va)
            va_logits = head(va_out)
            if residual:
                va_logits = va_logits + LP_va
            va_loss_t239 = float(F.cross_entropy(va_logits[:, -1], Y_va))
            if every_tick:
                y_va_exp = Y_va.unsqueeze(1).expand(-1, va_logits.shape[1])
                va_sel = float(F.cross_entropy(va_logits.reshape(-1, 4), y_va_exp.reshape(-1)))
            else:
                va_sel = va_loss_t239
            if va_sel < best_val:
                best_val = va_sel
                best_epoch = ep
                best_state = (
                    {k: v.detach().cpu().clone() for k, v in gru.state_dict().items()},
                    {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                )
            va_acc_t120 = float((va_logits[:, 120].argmax(-1) == Y_va).float().mean()) * 100.0
            va_acc_t239 = float((va_logits[:, -1].argmax(-1) == Y_va).float().mean()) * 100.0
        row = dict(
            epoch=ep,
            train_loss=round(tr_loss_sum / max(tr_n, 1), 4),
            val_loss_sel=round(va_sel, 4),
            val_loss_t239=round(va_loss_t239, 4),
            val_acc_t120=round(va_acc_t120, 2),
            val_acc_t239=round(va_acc_t239, 2),
        )
        history.append(row)
        if rs is not None:
            rs.log(
                {
                    "train/loss": row["train_loss"],
                    "eval/val_loss_sel": row["val_loss_sel"],
                    "eval/val_loss_t239": row["val_loss_t239"],
                    "eval/val_acc_t120": row["val_acc_t120"],
                    "eval/val_acc_t239": row["val_acc_t239"],
                },
                step=ep,
            )

    assert best_state is not None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            gru=best_state[0],
            head=best_state[1],
            mu=torch.from_numpy(mu),
            sd=torch.from_numpy(sd),
            in_dim=FLOW_DIM,
            hidden=hidden,
            every_tick=every_tick,
            opp_only=opp_only,
            residual=residual,
            placebo=placebo,
            best_epoch=best_epoch,
        ),
        out_path,
    )
    if rs is not None:
        rs.finish(summary={"best_epoch": best_epoch, "best_val_loss": round(best_val, 4),
                           "val_acc_t120": history[-1]["val_acc_t120"], "val_acc_t239": history[-1]["val_acc_t239"],
                           "ckpt_path": str(out_path)})
    return dict(name=name, every_tick=every_tick, opp_only=opp_only, residual=residual, placebo=placebo,
                best_epoch=best_epoch, best_val_loss=round(best_val, 4), last=history[-1])


@torch.no_grad()
def eval_encoder_openloop(enc_path: Path, X: np.ndarray, y: np.ndarray, device: str = "cpu") -> dict:
    d = torch.load(enc_path, map_location="cpu", weights_only=True)
    dev = torch.device(device)
    gru = torch.nn.GRU(d["in_dim"], d["hidden"], batch_first=True).to(dev).eval()
    head = torch.nn.Linear(d["hidden"], 4).to(dev).eval()
    gru.load_state_dict(d["gru"])
    head.load_state_dict(d["head"])
    mu = d["mu"].numpy().astype(np.float32)
    sd = d["sd"].numpy().astype(np.float32)
    opp_only = bool(d.get("opp_only", False))
    residual = bool(d.get("residual", False))
    log_p_cc = np.log(np.clip(X[:, :, 45:49], 1e-6, 1.0)).astype(np.float32)
    X_use = X * OPP_ONLY_MASK[None, None, :] if opp_only else X
    Xn = ((X_use - mu) / sd).astype(np.float32)
    probs = []
    for b in range(0, len(Xn), 256):
        out, _ = gru(torch.from_numpy(Xn[b : b + 256]).to(dev))
        logits = head(out)
        if residual:
            logits = logits + torch.from_numpy(log_p_cc[b : b + 256]).to(dev)
        probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    P = np.concatenate(probs, axis=0)
    return eval_probs_by_tick(P, y)


# ---------------------------------------------------------------------------
# Part B: VoI Surface & Law Fitting (pure numpy, globally optimal V0 closed form)
# ---------------------------------------------------------------------------
def _voi_worker(job):
    actor, table, mi, trev, deal_seed, ckpt = job
    return play_one_crn(actor, lambda d, s: NoisyChannelProvider(mi, trev, d, s), table, deal_seed, ppo_ckpt=ckpt)


def _plugin_worker(job):
    actor, table, enc_path, deal_seed, ckpt = job
    if enc_path is None:
        pf = lambda d, s: CardCountProvider()  # noqa: E731
    else:
        pf = lambda d, s: FlowGRUProvider(enc_path)  # noqa: E731
    return play_one_crn(actor, pf, table, deal_seed, ppo_ckpt=ckpt, record_ticks=CHECK_TICKS)


def fit_power_law(mis: np.ndarray, trevs: np.ndarray, y: np.ndarray, fix_gamma: float | None = None) -> tuple[float, float, float, float]:
    """Fit V(I, t) = V0 * (I/2)^gamma * (1 - t/240)^delta via coarse-to-fine grid + exact V0 LS."""
    x_i = np.clip(mis / 2.0, 1e-9, 1.0)
    x_t = np.clip(1.0 - trevs / 240.0, 1e-9, 1.0)

    def eval_grid(gammas, deltas):
        best = (float("inf"), 0.0, 1.0, 1.0)
        for g in gammas:
            gi = x_i ** g
            for d in deltas:
                f = gi * (x_t ** d)
                denom = float(np.dot(f, f))
                v0 = max(0.0, float(np.dot(f, y)) / denom) if denom > 1e-12 else 0.0
                sse = float(np.sum((y - v0 * f) ** 2))
                if sse < best[0]:
                    best = (sse, v0, float(g), float(d))
        return best

    g_grid = [fix_gamma] if fix_gamma is not None else np.linspace(0.2, 4.0, 77)
    d_grid = np.linspace(0.0, 3.0, 61)
    _, v0, g, d = eval_grid(g_grid, d_grid)
    # Local refinement
    g_ref = [fix_gamma] if fix_gamma is not None else np.linspace(max(0.05, g - 0.1), g + 0.1, 41)
    d_ref = np.linspace(max(0.0, d - 0.1), d + 0.1, 41)
    sse, v0, g, d = eval_grid(g_ref, d_ref)
    rmse = float(np.sqrt(sse / len(y)))
    return v0, g, d, rmse


def predict_power_law(v0: float, gamma: float, delta: float, mis: np.ndarray, trevs: np.ndarray) -> np.ndarray:
    return v0 * (np.clip(mis / 2.0, 0.0, 1.0) ** gamma) * (np.clip(1.0 - trevs / 240.0, 0.0, 1.0) ** delta)


def voi_trajectory_integral(v0: float, gamma: float, delta: float, ticks: list[int], delta_mi: list[float]) -> float:
    """Private-channel VoI trajectory integral: sum_k (dV/dI)|_{(I_mid, t_mid)} * dI_k
    using the monotonic non-decreasing envelope of delta_mi(t) = max(0, I_flow(t) - I_count(t))."""
    env = []
    cur = 0.0
    for v in delta_mi:
        cur = max(cur, max(0.0, float(v)))
        env.append(cur)
    total = 0.0
    # Contribution at t=0 if initial envelope > 0
    if env[0] > 0.0:
        total += float(predict_power_law(v0, gamma, delta, np.array([env[0]]), np.array([ticks[0]]))[0])
    for k in range(len(ticks) - 1):
        di = env[k + 1] - env[k]
        if di <= 1e-9:
            continue
        t_mid = 0.5 * (ticks[k] + ticks[k + 1])
        # Exact integral of dV/dI from env[k] to env[k+1] at fixed t_mid:
        v_hi = float(predict_power_law(v0, gamma, delta, np.array([env[k + 1]]), np.array([t_mid]))[0])
        v_lo = float(predict_power_law(v0, gamma, delta, np.array([env[k]]), np.array([t_mid]))[0])
        total += (v_hi - v_lo)
    return round(total, 3)


def boot_ci90(arr: np.ndarray, n_boot: int = 2000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    m = arr[idx].mean(axis=1)
    return [round(float(np.quantile(m, 0.05)), 3), round(float(np.quantile(m, 0.95)), 3)]


def bootstrap_law_params(
    mis_fit: np.ndarray,
    trevs_fit: np.ndarray,
    diffs_fit: np.ndarray,  # [N_pts, G]
    n_boot: int = 400,
    seed: int = 0,
) -> dict:
    """Fast deal-level paired bootstrap for (V0, gamma, delta) 90% CIs."""
    rng = np.random.default_rng(seed)
    G = diffs_fit.shape[1]
    x_i = np.clip(mis_fit / 2.0, 1e-9, 1.0)
    x_t = np.clip(1.0 - trevs_fit / 240.0, 1e-9, 1.0)
    # Precompute basis matrix for fast vectorized bootstrap search
    gs = np.linspace(0.2, 3.8, 73)
    ds = np.linspace(0.0, 2.8, 57)
    G_grid, D_grid = np.meshgrid(gs, ds, indexing="ij")
    G_flat, D_flat = G_grid.ravel(), D_grid.ravel()
    F_mat = (x_i[:, None] ** G_flat[None, :]) * (x_t[:, None] ** D_flat[None, :])  # [P, K]
    F_norm2 = np.sum(F_mat ** 2, axis=0)  # [K]

    v0s, gammas, deltas = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, G, size=G)
        y = diffs_fit[:, idx].mean(axis=1)  # [P]
        v0_all = np.maximum(0.0, (y @ F_mat) / np.maximum(F_norm2, 1e-12))
        sse = np.sum((y[:, None] - F_mat * v0_all[None, :]) ** 2, axis=0)
        best = int(np.argmin(sse))
        v0s.append(float(v0_all[best]))
        gammas.append(float(G_flat[best]))
        deltas.append(float(D_flat[best]))
    return dict(
        v0_ci90=[round(float(np.quantile(v0s, 0.05)), 2), round(float(np.quantile(v0s, 0.95)), 2)],
        gamma_ci90=[round(float(np.quantile(gammas, 0.05)), 3), round(float(np.quantile(gammas, 0.95)), 3)],
        delta_ci90=[round(float(np.quantile(deltas, 0.05)), 3), round(float(np.quantile(deltas, 0.95)), 3)],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-games", type=int, default=6000)
    ap.add_argument("--test-games", type=int, default=2000)
    ap.add_argument("--voi-games", type=int, default=1500)
    ap.add_argument("--plugin-games", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto", help="auto|cpu|cuda (for the 6 small GRU encoders)")
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints/ppo_v2.pt"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--kb-post", default="tsinghua/figgie-neon/e1-voi-and-chasm")
    ap.add_argument("--predictions", default="", help="comma-separated sealed prediction IDs")
    a = ap.parse_args()

    t0 = time.time()
    out_dir = Path(a.out)
    enc_dir = out_dir / "encoders"
    out_dir.mkdir(parents=True, exist_ok=True)
    enc_dir.mkdir(parents=True, exist_ok=True)

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    print(f"[Neon-E1] workers={a.workers} device={dev} train={a.train_games} test={a.test_games} "
          f"voi={a.voi_games} plugin={a.plugin_games}", flush=True)

    preds = [p for p in a.predictions.split(",") if p]
    rs = _init_rsrun(
        "tsinghua/figgie-neon/voi-law",
        os.environ.get("FIGGIE_RUN_NAME", "neon-e1-voi-and-chasm"),
        dict(
            train_games=a.train_games,
            test_games=a.test_games,
            voi_games=a.voi_games,
            plugin_games=a.plugin_games,
            epochs=a.epochs,
            tables=",".join(ALL_TABLES),
            actors=",".join(ACTORS),
        ),
        out_dir / "rsrun",
        predictions=preds,
        seed=200000,
        ticket=os.environ.get("COMPUTE_JOB"),
        tags={"rs.title": "Neon-E1 confirmatory: VoI scaling law V(I, t_rev) & Belief-to-Action Chasm"},
        links={"post": a.kb_post},
    )

    # ------------------------------------------------------------------
    # PART A: Stream one table at a time (keeps peak RAM < 1.5 GB on compute-01)
    # ------------------------------------------------------------------
    t_a = time.time()
    enc_by_table = {
        "T_probe": [
            ("armB_probe", dict(every_tick=False, opp_only=False, residual=False, placebo=False)),
            ("every_probe", dict(every_tick=True, opp_only=False, residual=True, placebo=False)),
        ],
        "T_eval": [
            ("every_eval", dict(every_tick=True, opp_only=False, residual=True, placebo=False)),
            ("every_eval_opponly", dict(every_tick=True, opp_only=True, residual=True, placebo=False)),
            ("placebo_eval", dict(every_tick=True, opp_only=False, residual=True, placebo=True)),
        ],
        "T_heldout": [
            ("every_heldout", dict(every_tick=True, opp_only=False, residual=True, placebo=False)),
        ],
    }
    enc_paths: dict[str, Path] = {}
    enc_train_info = {}
    for table in ALL_TABLES:
        print(f"[Part A] Recording {table} train ({a.train_games} games)...", flush=True)
        X_tr, y_tr, _ = record_table(table, a.ckpt, 200_000, a.train_games, a.workers)
        for ename, kw in enc_by_table[table]:
            print(f"[Part A] Training encoder {ename} on {table} ({kw})...", flush=True)
            epath = enc_dir / f"{ename}.pt"
            enc_train_info[ename] = train_flow_gru(
                ename, X_tr, y_tr, epath, epochs=a.epochs, device=dev, rs_parent_dir=out_dir, kb_post=a.kb_post, **kw
            )
            enc_paths[ename] = epath
            print(f"  done {ename}: {enc_train_info[ename]['last']}", flush=True)
        del X_tr, y_tr
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Open-loop information arrival curves + analytic baselines, streaming one test table at a time
    analytic = {}
    openloop: dict[str, dict] = {t: {} for t in ALL_TABLES}
    for tbl in ALL_TABLES:
        print(f"[Part A] Recording {tbl} open-loop test ({a.test_games} games)...", flush=True)
        X_te, y_te, h0_te = record_table(tbl, a.ckpt, 210_000, a.test_games, a.workers)
        p_hand = np.array([goal_posterior(h) for h in h0_te], dtype=np.float64)
        p_hand_seq = np.repeat(p_hand[:, None, :], X_te.shape[1], axis=1)
        p_cc_seq = X_te[:, :, 45:49].astype(np.float64)
        analytic[tbl] = dict(
            hand_only=eval_probs_by_tick(p_hand_seq, y_te),
            card_count=eval_probs_by_tick(p_cc_seq, y_te),
        )
        print(
            f"  {tbl} analytic t=120/239: hand={analytic[tbl]['hand_only']['120']['acc']}% "
            f"({analytic[tbl]['hand_only']['120']['mi_bits']}b) | "
            f"cc_t120={analytic[tbl]['card_count']['120']['acc']}% ({analytic[tbl]['card_count']['120']['mi_bits']}b) | "
            f"cc_t239={analytic[tbl]['card_count']['239']['acc']}% ({analytic[tbl]['card_count']['239']['mi_bits']}b)",
            flush=True,
        )
        for ename, epath in enc_paths.items():
            openloop[tbl][ename] = eval_encoder_openloop(epath, X_te, y_te, device=dev)
            if rs is not None and (
                (tbl == "T_eval" and ename in ("every_eval", "armB_probe", "every_probe", "every_eval_opponly", "placebo_eval"))
                or (tbl == "T_probe" and ename in ("every_probe", "armB_probe"))
                or (tbl == "T_heldout" and ename in ("every_heldout", "every_probe"))
            ):
                for tk in CHECK_TICKS:
                    row_tk = openloop[tbl][ename][str(tk)]
                    rs.log(
                        {
                            f"eval/info_{tbl}_{ename}_acc": row_tk["acc"],
                            f"eval/info_{tbl}_{ename}_mi_bits": row_tk["mi_bits"],
                        },
                        step=tk,
                    )
        if rs is not None:
            for tk in CHECK_TICKS:
                rs.log(
                    {
                        f"eval/info_{tbl}_card_count_acc": analytic[tbl]["card_count"][str(tk)]["acc"],
                        f"eval/info_{tbl}_card_count_mi_bits": analytic[tbl]["card_count"][str(tk)]["mi_bits"],
                        f"eval/info_{tbl}_hand_only_mi_bits": analytic[tbl]["hand_only"][str(tk)]["mi_bits"],
                    },
                    step=tk,
                )
        del X_te, y_te, h0_te, p_hand, p_hand_seq, p_cc_seq
        gc.collect()

    # Compact info summary with delta_mi over card_count
    info_summary = {}
    for tbl in ALL_TABLES:
        info_summary[tbl] = {"analytic": analytic[tbl], "encoders": openloop[tbl], "delta_mi_over_cc": {}}
        for ename in enc_paths:
            info_summary[tbl]["delta_mi_over_cc"][ename] = {
                str(tk): round(openloop[tbl][ename][str(tk)]["mi_bits"] - analytic[tbl]["card_count"][str(tk)]["mi_bits"], 4)
                for tk in CHECK_TICKS
            }
    # Convenience top-level numbers for sealable bindings
    info_bindings = {
        "T_eval_every_eval_t120_delta_mi": info_summary["T_eval"]["delta_mi_over_cc"]["every_eval"]["120"],
        "T_eval_every_eval_t239_delta_mi": info_summary["T_eval"]["delta_mi_over_cc"]["every_eval"]["239"],
        "T_eval_armB_probe_t120_delta_mi": info_summary["T_eval"]["delta_mi_over_cc"]["armB_probe"]["120"],
        "T_eval_every_probe_t120_delta_mi": info_summary["T_eval"]["delta_mi_over_cc"]["every_probe"]["120"],
        "T_probe_every_probe_t120_delta_mi": info_summary["T_probe"]["delta_mi_over_cc"]["every_probe"]["120"],
        "T_probe_armB_probe_t120_delta_mi": info_summary["T_probe"]["delta_mi_over_cc"]["armB_probe"]["120"],
        "T_heldout_every_heldout_t120_delta_mi": info_summary["T_heldout"]["delta_mi_over_cc"]["every_heldout"]["120"],
        "placebo_max_abs_delta_mi_bits": round(
            max(abs(info_summary["T_eval"]["delta_mi_over_cc"]["placebo_eval"][str(tk)]) for tk in CHECK_TICKS), 4
        ),
    }
    print(f"[Part A] Done in {round(time.time() - t_a, 1)}s | bindings={json.dumps(info_bindings)}", flush=True)

    # ------------------------------------------------------------------
    # PART B: 2D Value-of-Information Surface V(I, t_rev) on T_eval & T_heldout
    # ------------------------------------------------------------------
    t_b = time.time()
    voi_deals = list(range(220_000, 220_000 + a.voi_games))
    fit_points = [(mi, tr) for mi in VOI_FIT_MIS for tr in VOI_FIT_TREVS]
    all_voi_pts = [(0.0, 0)] + fit_points + VOI_HOLDOUT
    voi_results: dict[str, dict] = {}
    matched_enc_by_table = {"T_eval": "every_eval", "T_probe": "every_probe", "T_heldout": "every_heldout"}

    with Pool(a.workers) as pool:
        for tbl in VOI_TABLES:
            voi_results[tbl] = {}
            for actor in ACTORS:
                print(f"[Part B] VoI surface {tbl} x {actor} ({len(all_voi_pts)} pts x {a.voi_games} deals)...", flush=True)
                raw = {}
                for mi, tr in all_voi_pts:
                    jobs = [(actor, tbl, mi, tr, d, a.ckpt) for d in voi_deals]
                    rows = pool.map(_voi_worker, jobs)
                    raw[(mi, tr)] = np.array([r["profit"] for r in rows], dtype=np.float64)
                base = raw[(0.0, 0)]
                pts_table = []
                for mi, tr in all_voi_pts:
                    diff = raw[(mi, tr)] - base
                    pts_table.append(
                        dict(
                            mi=mi,
                            t_rev=tr,
                            split="base" if mi == 0.0 else ("fit" if (mi, tr) in fit_points else "holdout"),
                            profit=round(float(raw[(mi, tr)].mean()), 3),
                            gain=round(float(diff.mean()), 3),
                            gain_ci90=boot_ci90(diff),
                        )
                    )
                    if rs is not None and tr in (0, 120):
                        rs.log({f"eval/voi_{tbl}_{actor}_t{tr}_gain": round(float(diff.mean()), 3)}, step=int(round(mi * 100)))

                # Fit Law A (power), Law B (linear gamma=1), Law C (null) on 16 interior points
                mis_f = np.array([p[0] for p in fit_points], dtype=np.float64)
                trs_f = np.array([p[1] for p in fit_points], dtype=np.float64)
                diffs_f = np.stack([raw[p] - base for p in fit_points], axis=0)  # [16, G]
                y_f = diffs_f.mean(axis=1)

                v0_a, gam_a, del_a, rmse_fit_a = fit_power_law(mis_f, trs_f, y_f, fix_gamma=None)
                v0_b, _, del_b, rmse_fit_b = fit_power_law(mis_f, trs_f, y_f, fix_gamma=1.0)
                boot_ci = bootstrap_law_params(mis_f, trs_f, diffs_f, n_boot=400, seed=0)

                # Evaluate out-of-grid holdout RMSE & R^2
                mis_h = np.array([p[0] for p in VOI_HOLDOUT], dtype=np.float64)
                trs_h = np.array([p[1] for p in VOI_HOLDOUT], dtype=np.float64)
                y_h = np.array([(raw[p] - base).mean() for p in VOI_HOLDOUT], dtype=np.float64)
                pred_a = predict_power_law(v0_a, gam_a, del_a, mis_h, trs_h)
                pred_b = predict_power_law(v0_b, 1.0, del_b, mis_h, trs_h)
                rmse_h_a = float(np.sqrt(np.mean((y_h - pred_a) ** 2)))
                rmse_h_b = float(np.sqrt(np.mean((y_h - pred_b) ** 2)))
                rmse_h_null = float(np.sqrt(np.mean(y_h ** 2)))
                ss_tot = float(np.sum((y_h - y_h.mean()) ** 2)) + 1e-12
                r2_h_a = float(1.0 - np.sum((y_h - pred_a) ** 2) / ss_tot)
                r2_h_b = float(1.0 - np.sum((y_h - pred_b) ** 2) / ss_tot)

                # Private-channel VoI trajectory integral for matched real order flow
                m_enc = matched_enc_by_table[tbl]
                dmi_curve = [info_summary[tbl]["delta_mi_over_cc"][m_enc][str(tk)] for tk in CHECK_TICKS]
                pred_flow_private = voi_trajectory_integral(v0_a, gam_a, del_a, list(CHECK_TICKS), dmi_curve)

                oracle_diff = raw[(2.0, 0)] - base
                voi_results[tbl][actor] = dict(
                    base_profit=round(float(base.mean()), 3),
                    oracle_gain=round(float(oracle_diff.mean()), 3),
                    oracle_gain_ci90=boot_ci90(oracle_diff),
                    law_power=dict(
                        v0=round(v0_a, 3),
                        gamma=round(gam_a, 3),
                        delta=round(del_a, 3),
                        **boot_ci,
                        fit_rmse=round(rmse_fit_a, 3),
                        holdout_rmse=round(rmse_h_a, 3),
                        holdout_r2=round(r2_h_a, 4),
                        holdout_preds=[round(float(x), 3) for x in pred_a],
                    ),
                    law_linear=dict(
                        v0=round(v0_b, 3),
                        gamma=1.0,
                        delta=round(del_b, 3),
                        fit_rmse=round(rmse_fit_b, 3),
                        holdout_rmse=round(rmse_h_b, 3),
                        holdout_r2=round(r2_h_b, 4),
                        holdout_preds=[round(float(x), 3) for x in pred_b],
                    ),
                    law_null=dict(holdout_rmse=round(rmse_h_null, 3)),
                    holdout_obs=[round(float(x), 3) for x in y_h],
                    pred_matched_flow_private_usd=pred_flow_private,
                    points=pts_table,
                )
                print(
                    f"  {tbl} {actor}: oracle={voi_results[tbl][actor]['oracle_gain']:+.2f} | "
                    f"V0={v0_a:.2f} gamma={gam_a:.2f} {boot_ci['gamma_ci90']} delta={del_a:.2f} {boot_ci['delta_ci90']} | "
                    f"holdout_RMSE power={rmse_h_a:.2f} linear={rmse_h_b:.2f} | flow_pred={pred_flow_private:+.2f}",
                    flush=True,
                )

    print(f"[Part B] Done in {round(time.time() - t_b, 1)}s", flush=True)

    # ------------------------------------------------------------------
    # PART C: Zero-Shot Plug-In, Closed-Loop Shift Audit & H_priced_in
    # ------------------------------------------------------------------
    t_c = time.time()
    plugin_deals = list(range(220_000, 220_000 + a.plugin_games))
    plugin_results: dict[str, dict] = {}
    priced_in: dict[str, dict] = {}

    with Pool(a.workers) as pool:
        for tbl in ALL_TABLES:
            plugin_results[tbl] = {}
            priced_in[tbl] = {}
            arms = [
                ("card_count", None),
                ("placebo_flow", enc_paths["placebo_eval"]),
                ("armB_probe", enc_paths["armB_probe"]),
                ("every_probe", enc_paths["every_probe"]),
                ("every_matched", enc_paths[matched_enc_by_table[tbl]]),
            ]
            if tbl == "T_eval":
                arms.append(("every_eval_opponly", enc_paths["every_eval_opponly"]))

            for actor in ACTORS:
                print(f"[Part C] Plug-in {tbl} x {actor} ({len(arms)} arms x {a.plugin_games} deals)...", flush=True)
                arm_profits = {}
                arm_detail = {}
                for arm_name, epath in arms:
                    jobs = [(actor, tbl, str(epath) if epath else None, d, a.ckpt) for d in plugin_deals]
                    rows = pool.map(_plugin_worker, jobs)
                    prof = np.array([r["profit"] for r in rows], dtype=np.float64)
                    goals = np.array([r["goal"] for r in rows], dtype=np.int64)
                    b_by_tick = {
                        tk: np.array([r["beliefs"][tk] for r in rows], dtype=np.float64)
                        for tk in CHECK_TICKS
                        if tk in rows[0].get("beliefs", {})
                    }
                    cl_scores = score_belief_log(goals, b_by_tick) if b_by_tick else {}
                    arm_profits[arm_name] = prof
                    arm_detail[arm_name] = dict(
                        profit=round(float(prof.mean()), 3),
                        profit_ci90=boot_ci90(prof),
                        win_rate=round(float(np.mean([r["win"] for r in rows])), 4),
                        lifts=round(float(np.mean([r["lifts"] for r in rows])), 3),
                        closed_loop_belief=cl_scores,
                    )

                base = arm_profits["card_count"]
                for arm_name, _ in arms:
                    diff = arm_profits[arm_name] - base
                    arm_detail[arm_name]["gain_vs_base"] = round(float(diff.mean()), 3)
                    arm_detail[arm_name]["gain_vs_base_ci90"] = boot_ci90(diff)
                    # Closed-loop vs open-loop MI shift at t=120 & t=239
                    if arm_name != "card_count":
                        enc_key = matched_enc_by_table[tbl] if arm_name == "every_matched" else (
                            "placebo_eval" if arm_name == "placebo_flow" else arm_name
                        )
                        ol = openloop[tbl][enc_key]
                        cl = arm_detail[arm_name]["closed_loop_belief"]
                        arm_detail[arm_name]["shift_t120_mi_bits"] = round(cl["120"]["mi_bits"] - ol["120"]["mi_bits"], 4)
                        arm_detail[arm_name]["shift_t239_mi_bits"] = round(cl["239"]["mi_bits"] - ol["239"]["mi_bits"], 4)

                # Paired contrasts separating H2a (every-tick vs armB) and H2b (matched vs probe)
                d_h2a = arm_profits["every_probe"] - arm_profits["armB_probe"]
                d_h2b = arm_profits["every_matched"] - arm_profits["every_probe"]
                d_h2_tot = arm_profits["every_matched"] - arm_profits["armB_probe"]
                contrasts = dict(
                    every_probe_minus_armB=dict(value=round(float(d_h2a.mean()), 3), ci90=boot_ci90(d_h2a)),
                    matched_minus_every_probe=dict(value=round(float(d_h2b.mean()), 3), ci90=boot_ci90(d_h2b)),
                    matched_minus_armB=dict(value=round(float(d_h2_tot.mean()), 3), ci90=boot_ci90(d_h2_tot)),
                )
                if "every_eval_opponly" in arm_profits:
                    d_opp = arm_profits["every_eval_opponly"] - arm_profits["every_matched"]
                    contrasts["opponly_minus_matched"] = dict(value=round(float(d_opp.mean()), 3), ci90=boot_ci90(d_opp))

                plugin_results[tbl][actor] = dict(arms=arm_detail, contrasts=contrasts)

                # H_priced_in comparison (realized matched-table gain vs private-channel VoI integral)
                if tbl in voi_results:
                    realized = arm_detail["every_matched"]["gain_vs_base"]
                    pred_priv = voi_results[tbl][actor]["pred_matched_flow_private_usd"]
                    ratio = round(realized / pred_priv, 3) if pred_priv > 0.25 else None
                    priced_in[tbl][actor] = dict(
                        realized_matched_usd=realized,
                        realized_ci90=arm_detail["every_matched"]["gain_vs_base_ci90"],
                        private_voi_integral_usd=pred_priv,
                        realized_over_private_ratio=ratio,
                    )
                print(
                    f"  {tbl} {actor}: base={arm_detail['card_count']['profit']:+.2f} | "
                    f"placebo={arm_detail['placebo_flow']['gain_vs_base']:+.2f} | "
                    f"armB={arm_detail['armB_probe']['gain_vs_base']:+.2f} | "
                    f"every_probe={arm_detail['every_probe']['gain_vs_base']:+.2f} | "
                    f"matched={arm_detail['every_matched']['gain_vs_base']:+.2f} {arm_detail['every_matched']['gain_vs_base_ci90']}",
                    flush=True,
                )

    print(f"[Part C] Done in {round(time.time() - t_c, 1)}s", flush=True)

    # Placebos & Kill gate evaluation
    placebo_ok_mi = info_bindings["placebo_max_abs_delta_mi_bits"] <= 0.02
    placebo_gains = [
        plugin_results[tbl][actor]["arms"]["placebo_flow"]["gain_vs_base"]
        for tbl in ALL_TABLES
        for actor in ACTORS
    ]
    placebo_max_abs_usd = round(max(abs(x) for x in placebo_gains), 3)
    placebo_ok_usd = placebo_max_abs_usd <= 1.5
    max_matched_gain_teval = max(
        plugin_results["T_eval"][actor]["arms"]["every_matched"]["gain_vs_base"] for actor in ACTORS
    )
    kill_belief_fix = bool(
        info_bindings["T_eval_every_eval_t120_delta_mi"] < 0.03 and max_matched_gain_teval < 2.0
    )
    scale_belief_fix = bool(max_matched_gain_teval >= 4.0)

    from provenance import flag_exploratory, provenance

    prov = provenance(script="scripts/neon_e1_voi.py")
    evaluator_stamp = f"neon_e1_voi@{prov['code_commit'][:12]}"

    # Flat sealable bindings for /api/addons/platform/predict
    bindings = dict(
        evaluator=evaluator_stamp,
        # Primary VoI law exponents (T_eval)
        voi_teval_ppo_gamma=voi_results["T_eval"]["PPOv2"]["law_power"]["gamma"],
        voi_teval_ppo_delta=voi_results["T_eval"]["PPOv2"]["law_power"]["delta"],
        voi_teval_ppo_oracle_gain=voi_results["T_eval"]["PPOv2"]["oracle_gain"],
        voi_teval_amm_gamma=voi_results["T_eval"]["AdaptiveMM"]["law_power"]["gamma"],
        voi_teval_amm_delta=voi_results["T_eval"]["AdaptiveMM"]["law_power"]["delta"],
        voi_teval_amm_oracle_gain=voi_results["T_eval"]["AdaptiveMM"]["oracle_gain"],
        voi_teval_bayes_gamma=voi_results["T_eval"]["Bayesian"]["law_power"]["gamma"],
        voi_teval_bayes_oracle_gain=voi_results["T_eval"]["Bayesian"]["oracle_gain"],
        # Held-out opponent breadth VoI exponents (T_heldout)
        voi_theldout_ppo_gamma=voi_results["T_heldout"]["PPOv2"]["law_power"]["gamma"],
        voi_theldout_amm_gamma=voi_results["T_heldout"]["AdaptiveMM"]["law_power"]["gamma"],
        voi_theldout_amm_oracle_gain=voi_results["T_heldout"]["AdaptiveMM"]["oracle_gain"],
        # Information arrival & H2 alignment
        **info_bindings,
        # Plug-in & H2/H3/H_priced_in
        plugin_teval_ppo_matched_gain=plugin_results["T_eval"]["PPOv2"]["arms"]["every_matched"]["gain_vs_base"],
        plugin_teval_ppo_armB_gain=plugin_results["T_eval"]["PPOv2"]["arms"]["armB_probe"]["gain_vs_base"],
        plugin_teval_ppo_matched_minus_armB=plugin_results["T_eval"]["PPOv2"]["contrasts"]["matched_minus_armB"]["value"],
        plugin_teval_amm_matched_gain=plugin_results["T_eval"]["AdaptiveMM"]["arms"]["every_matched"]["gain_vs_base"],
        plugin_teval_amm_armB_gain=plugin_results["T_eval"]["AdaptiveMM"]["arms"]["armB_probe"]["gain_vs_base"],
        plugin_teval_bayes_matched_gain=plugin_results["T_eval"]["Bayesian"]["arms"]["every_matched"]["gain_vs_base"],
        plugin_tprobe_amm_matched_gain=plugin_results["T_probe"]["AdaptiveMM"]["arms"]["every_matched"]["gain_vs_base"],
        plugin_theldout_amm_matched_gain=plugin_results["T_heldout"]["AdaptiveMM"]["arms"]["every_matched"]["gain_vs_base"],
        plugin_teval_ppo_placebo_gain=plugin_results["T_eval"]["PPOv2"]["arms"]["placebo_flow"]["gain_vs_base"],
        plugin_teval_amm_placebo_gain=plugin_results["T_eval"]["AdaptiveMM"]["arms"]["placebo_flow"]["gain_vs_base"],
        placebo_max_abs_usd=placebo_max_abs_usd,
        priced_in_teval_ppo_ratio=priced_in["T_eval"]["PPOv2"]["realized_over_private_ratio"],
        priced_in_teval_amm_ratio=priced_in["T_eval"]["AdaptiveMM"]["realized_over_private_ratio"],
    )

    summary = dict(
        evaluator=evaluator_stamp,
        seconds=round(time.time() - t0, 1),
        gates=dict(
            placebo_ok_mi=placebo_ok_mi,
            placebo_ok_usd=placebo_ok_usd,
            valid=bool(placebo_ok_mi and placebo_ok_usd),
            kill_belief_fix=kill_belief_fix,
            scale_belief_fix=scale_belief_fix,
            max_matched_gain_teval=max_matched_gain_teval,
        ),
        bindings=bindings,
        encoders_train=enc_train_info,
        info_curves=info_summary,
        voi_surface=voi_results,
        plugin_eval=plugin_results,
        priced_in=priced_in,
        _provenance=prov,
    )
    summary = flag_exploratory(summary)
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    (out_dir / "DONE").write_text(f"{evaluator_stamp}\n")

    if rs is not None:
        rs.artifact(summary_path)
        rs.finish(
            summary=dict(
                evaluator=evaluator_stamp,
                valid=summary["gates"]["valid"],
                voi_teval_ppo_gamma=bindings["voi_teval_ppo_gamma"],
                voi_teval_amm_gamma=bindings["voi_teval_amm_gamma"],
                plugin_teval_ppo_matched_gain=bindings["plugin_teval_ppo_matched_gain"],
                plugin_teval_amm_matched_gain=bindings["plugin_teval_amm_matched_gain"],
            )
        )
    print(f"[Neon-E1] Complete in {summary['seconds']}s -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
