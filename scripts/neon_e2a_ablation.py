"""Neon-E2a evaluator: Quotes vs Executed Trades, Cross-Recorder H4 Symmetry, & CardCounter Anomaly Audit.

Disjoint seed blocks:
  - Exploratory pilot (--pilot): train 250_000..250_499, test 255_000..255_199, plugin 258_000..258_199
  - Confirmatory Neon-E2a:       train 300_000..305_999, test 310_000..311_999, plugin 320_000..321_999

Answers three sharp questions before launching Neon-E2b (PPO training ablation):
  1. Post-mortem #6710 rival: how much of +35.70 $/game (and +11.93 on T_heldout) comes from
     static resting quotes (quotes_only) vs genuine executed trade flow (trades_only) vs both?
  2. Cross-recorder symmetry of the Self-Confounding Belief Trap (H4): when the encoder is trained
     on Bayesian recorder trajectories instead of PPOv2, does full-85-d symmetrically collapse on
     PPOv2/AdaptiveMM while opponly rescues them?
  3. CardCounter MI anomaly audit (Demis/Feynman #2): verify zero lower-bound bugs in CardCounter.L
     and quantify hypergeometric selection-bias miscalibration (P_cc(true_goal) < 0.01 when c_goal >= 8).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from figgie.actions import decode, legal_mask  # noqa: E402
from figgie.agents import cs224r as C  # noqa: E402
from figgie.agents.registry import make as make_agent  # noqa: E402
from figgie.belief import goal_posterior  # noqa: E402
from figgie.engine import PARTNER, play  # noqa: E402
from figgie.rl.features import FLOW_DIM, FlowFeaturizer  # noqa: E402
from figgie.rl.neon_belief import (  # noqa: E402
    CHECK_TICKS,
    FEATURE_MASKS,
    TABLES,
    CardCountProvider,
    FlowGRUProvider,
    HandOnlyProvider,
    load_ppo_cached,
    play_one_crn,
    score_belief_log,
)
from neon_e1_voi import _init_rsrun, boot_ci90, eval_probs_by_tick  # noqa: E402

ALL_TABLES = ["T_eval", "T_probe", "T_heldout"]


class _RecorderAgent:
    """Records full 85-d FlowFeaturizer trajectories while acting as either PPOv2 or Bayesian,
    plus CardCounter lower-bound validity diagnostics."""

    def __init__(self, rec_kind: str, net=None, seed: int = 0):
        self.rec_kind = rec_kind
        self.net = net
        self.seed = seed
        self.xs = []
        self.counts_log = []
        self.lb_violations = 0
        self.hand0 = None

    def reset(self, obs):
        self.feat = FlowFeaturizer(obs)
        self.xs = []
        self.counts_log = []
        self.lb_violations = 0
        self.hand0 = tuple(obs.initial_hand)
        if self.rec_kind == "PPOv2":
            self.h = self.net.init_state(1)
        elif self.rec_kind == "Bayesian":
            self.agent = C.Bayesian(seed=self.seed)
            self.agent.reset(obs)
        else:
            raise ValueError(self.rec_kind)

    @torch.no_grad()
    def act(self, obs):
        x85 = self.feat(obs)
        self.xs.append(x85)
        if obs.tick in CHECK_TICKS:
            self.counts_log.append((obs.tick, self.feat.counts))
            # Audit: verify CardCounter.L[p][s] <= true hand[p][s] for every player and suit
            g = obs.game
            for p in range(g.n):
                for s in range(4):
                    if self.feat.cc.L[p][s] > g.hands[p][s]:
                        self.lb_violations += 1
        if self.rec_kind == "PPOv2":
            x69 = torch.from_numpy(x85[:69]).unsqueeze(0)
            m = torch.from_numpy(legal_mask(obs)).unsqueeze(0)
            logits, _, self.h = self.net.step(x69, self.h, m)
            return decode(int(logits.argmax(-1)))
        return self.agent.act(obs)


def _record_chunk(job):
    table_name, rec_kind, ckpt, deal_seeds = job
    torch.set_num_threads(1)
    net = load_ppo_cached(ckpt) if rec_kind == "PPOv2" else None
    opp_names = TABLES[table_name]
    out = []
    for g in deal_seeds:
        rot = g % 4
        names = ["EGO"] + opp_names
        seated = names[rot:] + names[:rot]
        ego_seat = seated.index("EGO")
        ego = _RecorderAgent(rec_kind, net=net, seed=g * 10 + ego_seat)
        agents = [ego if n == "EGO" else make_agent(n, seed=g * 10 + i) for i, n in enumerate(seated)]
        res = play(agents, seed=1_000_000 + g)
        out.append((
            g,
            int(res.game.goal),
            int(res.game.sizes[res.game.goal]),
            ego.hand0,
            np.stack(ego.xs).astype(np.float32),
            dict(ego.counts_log),
            ego.lb_violations,
        ))
    return out


def record_table(table_name: str, rec_kind: str, ckpt: str, start_seed: int, n_games: int, workers: int):
    seeds = list(range(start_seed, start_seed + n_games))
    chunks = [(table_name, rec_kind, ckpt, seeds[w::workers]) for w in range(workers)]
    with Pool(workers) as pool:
        got = sorted((r for c in pool.map(_record_chunk, chunks) for r in c), key=lambda r: r[0])
    X = np.stack([r[4] for r in got])
    y = np.array([r[1] for r in got], dtype=np.int64)
    goal_sizes = np.array([r[2] for r in got], dtype=np.int64)
    hands0 = [r[3] for r in got]
    counts_logs = [r[5] for r in got]
    lb_violations = int(sum(r[6] for r in got))
    return X, y, goal_sizes, hands0, counts_logs, lb_violations


def audit_card_counter(X: np.ndarray, y: np.ndarray, goal_sizes: np.ndarray, hands0: list, counts_logs: list, lb_violations: int) -> dict:
    """Quantify why CardCounter has lower MI than hand_only despite higher accuracy."""
    p_hand = np.array([goal_posterior(h) for h in hands0], dtype=np.float64)
    p_cc_120 = np.clip(X[:, 120, 45:49].astype(np.float64), 1e-6, 1.0)
    p_cc_239 = np.clip(X[:, 239, 45:49].astype(np.float64), 1e-6, 1.0)
    idx = np.arange(len(y))
    p_true_hand = p_hand[idx, y]
    p_true_120 = p_cc_120[idx, y]
    p_true_239 = p_cc_239[idx, y]

    # Check catastrophic miscalibration (p_cc(true_goal) < 0.01) and 12-card-suit partner-flip mechanism
    c_goal_120 = np.array([cl[120][y[i]] for i, cl in enumerate(counts_logs)], dtype=np.int64)
    c_goal_239 = np.array([cl[239][y[i]] for i, cl in enumerate(counts_logs)], dtype=np.int64)
    pred_239 = p_cc_239.argmax(axis=1)
    partners = np.array([PARTNER[g] for g in y], dtype=np.int64)
    cat_120 = p_true_120 < 0.01
    cat_239 = p_true_239 < 0.01
    partner_flip_when_cat = float((pred_239[cat_239] == partners[cat_239]).mean()) if cat_239.any() else 0.0
    high_c_when_cat = float((c_goal_239[cat_239] >= 8).mean()) if cat_239.any() else 0.0
    ce_hand = float(-np.log2(np.clip(p_true_hand, 1e-6, 1.0)).mean())
    ce_120 = float(-np.log2(p_true_120).mean())
    ce_239 = float(-np.log2(p_true_239).mean())
    # Re-evaluate CardCounter with mild temperature/floor smoothing (0.95*p + 0.05*0.25) to isolate overconfidence penalty
    p_smooth_239 = 0.95 * p_cc_239 + 0.05 * 0.25
    ce_smooth_239 = float(-np.log2(p_smooth_239[idx, y]).mean())
    return dict(
        lb_violations=lb_violations,
        hand_acc=round(float((p_hand.argmax(1) == y).mean()) * 100, 3),
        hand_mi_bits=round(2.0 - ce_hand, 4),
        cc_t120_acc=round(float((p_cc_120.argmax(1) == y).mean()) * 100, 3),
        cc_t120_mi_bits=round(2.0 - ce_120, 4),
        cc_t239_acc=round(float((pred_239 == y).mean()) * 100, 3),
        cc_t239_mi_bits=round(2.0 - ce_239, 4),
        cc_t239_smooth05_mi_bits=round(2.0 - ce_smooth_239, 4),
        catastrophic_p_lt_001_rate_t120=round(float(cat_120.mean()) * 100, 3),
        catastrophic_p_lt_001_rate_t239=round(float(cat_239.mean()) * 100, 3),
        mean_c_goal_when_cat_t239=round(float(c_goal_239[cat_239].mean()), 2) if cat_239.any() else 0.0,
        frac_c_goal_ge8_when_cat_t239=round(high_c_when_cat, 4),
        frac_partner_flip_when_cat_t239=round(partner_flip_when_cat, 4),
        frac_10card_goal_when_cat_t239=round(float((goal_sizes[cat_239] == 10).mean()), 4) if cat_239.any() else 0.0,
    )


def train_masked_gru(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    hands0: list,
    out_path: Path,
    *,
    mask_kind: str = "opponly",
    placebo: bool = False,
    hidden: int = 128,
    epochs: int = 20,
    batch_size: int = 128,
    device: str = "cpu",
    rs_parent_dir: Path | None = None,
    kb_post: str = "tsinghua/figgie-neon/e2a-quotes-trades-and-h4",
    track: str = "tsinghua/figgie-neon/e2a-ablation",
) -> dict:
    torch.manual_seed(0)
    # Exact zero-selection-bias Bayes prior: log P(goal | initial_hand), broadcast across all ticks
    p_hand = np.array([goal_posterior(h) for h in hands0], dtype=np.float32)
    log_p_hand = np.repeat(np.log(np.clip(p_hand, 1e-6, 1.0))[:, None, :], X.shape[1], axis=1)
    X_raw = X[np.random.default_rng(0).permutation(len(y))] if placebo else X
    mask = FEATURE_MASKS[mask_kind]
    X_use = X_raw * mask[None, None, :] if mask is not None else X_raw
    mu = X_use.reshape(-1, FLOW_DIM).mean(axis=0).astype(np.float32)
    sd = (X_use.reshape(-1, FLOW_DIM).std(axis=0) + 1e-6).astype(np.float32)
    Xn = ((X_use - mu) / sd).astype(np.float32)

    perm = np.random.default_rng(1).permutation(len(y))
    n_val = max(1, len(y) // 10)
    va_idx, tr_idx = perm[:n_val], perm[n_val:]

    dev = torch.device(device)
    gru = torch.nn.GRU(FLOW_DIM, hidden, batch_first=True).to(dev)
    head = torch.nn.Linear(hidden, 4).to(dev)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    opt = torch.optim.Adam(list(gru.parameters()) + list(head.parameters()), lr=3e-3, weight_decay=1e-4)

    rs = _init_rsrun(
        track,
        f"enc-{name}",
        dict(encoder=name, mask_kind=mask_kind, placebo=placebo, residual_base="hand", hidden=hidden, epochs=epochs, n_train=len(tr_idx)),
        rs_parent_dir / f"rsrun_enc_{name}",
        seed=0,
        tags={"rs.title": f"Neon-E2a flow encoder: {name} ({mask_kind}, hand-prior residual)"},
        links={"post": kb_post},
    ) if rs_parent_dir is not None else None

    Xn_tr = torch.from_numpy(Xn[tr_idx])
    LP_tr = torch.from_numpy(log_p_hand[tr_idx])
    Y_tr = torch.from_numpy(y[tr_idx])
    Xn_va = torch.from_numpy(Xn[va_idx]).to(dev)
    LP_va = torch.from_numpy(log_p_hand[va_idx]).to(dev)
    Y_va = torch.from_numpy(y[va_idx]).to(dev)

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
    gen = torch.Generator().manual_seed(0)
    last_row = {}
    for ep in range(1, epochs + 1):
        gru.train(); head.train()
        tr_sum, tr_n = 0.0, 0
        for b in torch.randperm(len(tr_idx), generator=gen).split(batch_size):
            xb, yb = Xn_tr[b].to(dev), Y_tr[b].to(dev)
            out, _ = gru(xb)
            logits = head(out) + LP_tr[b].to(dev)
            yb_exp = yb.unsqueeze(1).expand(-1, logits.shape[1])
            loss = F.cross_entropy(logits.reshape(-1, 4), yb_exp.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            tr_sum += float(loss.detach()) * len(b); tr_n += len(b)
        gru.eval(); head.eval()
        with torch.no_grad():
            va_out, _ = gru(Xn_va)
            va_logits = head(va_out) + LP_va
            y_va_exp = Y_va.unsqueeze(1).expand(-1, va_logits.shape[1])
            va_sel = float(F.cross_entropy(va_logits.reshape(-1, 4), y_va_exp.reshape(-1)))
            va_acc_120 = float((va_logits[:, 120].argmax(-1) == Y_va).float().mean()) * 100.0
            va_acc_239 = float((va_logits[:, -1].argmax(-1) == Y_va).float().mean()) * 100.0
            if va_sel < best_val:
                best_val = va_sel
                best_epoch = ep
                best_state = (
                    {k: v.detach().cpu().clone() for k, v in gru.state_dict().items()},
                    {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                )
        last_row = dict(epoch=ep, train_loss=round(tr_sum / max(tr_n, 1), 4), val_loss=round(va_sel, 4),
                        val_acc_t120=round(va_acc_120, 2), val_acc_t239=round(va_acc_239, 2))
        if rs is not None:
            rs.log({"train/loss": last_row["train_loss"], "eval/val_loss": last_row["val_loss"],
                    "eval/val_acc_t120": last_row["val_acc_t120"], "eval/val_acc_t239": last_row["val_acc_t239"]}, step=ep)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            gru=best_state[0],
            head=best_state[1],
            mu=torch.from_numpy(mu),
            sd=torch.from_numpy(sd),
            in_dim=FLOW_DIM,
            hidden=hidden,
            every_tick=True,
            mask_kind=mask_kind,
            opp_only=(mask_kind == "opponly"),
            residual=True,
            residual_base="hand",
            placebo=placebo,
            best_epoch=best_epoch,
        ),
        out_path,
    )
    if rs is not None:
        rs.finish(summary={"best_epoch": best_epoch, "best_val_loss": round(best_val, 4), "ckpt_path": str(out_path)})
    return dict(name=name, mask_kind=mask_kind, placebo=placebo, residual_base="hand", best_epoch=best_epoch, best_val_loss=round(best_val, 4), last=last_row)


@torch.no_grad()
def eval_openloop_masked(enc_path: Path, X: np.ndarray, y: np.ndarray, hands0: list, device: str = "cpu") -> dict:
    d = torch.load(enc_path, map_location="cpu", weights_only=True)
    dev = torch.device(device)
    gru = torch.nn.GRU(d["in_dim"], d["hidden"], batch_first=True).to(dev).eval()
    head = torch.nn.Linear(d["hidden"], 4).to(dev).eval()
    gru.load_state_dict(d["gru"]); head.load_state_dict(d["head"])
    mu, sd = d["mu"].numpy().astype(np.float32), d["sd"].numpy().astype(np.float32)
    mask = FEATURE_MASKS[d["mask_kind"]]
    p_hand = np.array([goal_posterior(h) for h in hands0], dtype=np.float32)
    log_p_base = np.repeat(np.log(np.clip(p_hand, 1e-6, 1.0))[:, None, :], X.shape[1], axis=1)
    X_use = X * mask[None, None, :] if mask is not None else X
    Xn = ((X_use - mu) / sd).astype(np.float32)
    probs = []
    for b in range(0, len(Xn), 256):
        out, _ = gru(torch.from_numpy(Xn[b : b + 256]).to(dev))
        logits = head(out) + torch.from_numpy(log_p_base[b : b + 256]).to(dev)
        probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return eval_probs_by_tick(np.concatenate(probs, axis=0), y)


def _plugin_worker(job):
    actor, table, arm_tag, enc_path, deal_seed, ckpt = job
    if arm_tag == "hand_only":
        pf = lambda d, s: HandOnlyProvider()  # noqa: E731
    elif arm_tag == "card_count":
        pf = lambda d, s: CardCountProvider()  # noqa: E731
    else:
        pf = lambda d, s: FlowGRUProvider(enc_path)  # noqa: E731
    return play_one_crn(actor, pf, table, deal_seed, ppo_ckpt=ckpt, record_ticks=CHECK_TICKS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="2-3 min exploratory magnitude pilot on disjoint 250k seeds")
    ap.add_argument("--train-games", type=int, default=6000)
    ap.add_argument("--test-games", type=int, default=2000)
    ap.add_argument("--plugin-games", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints/ppo_v2.pt"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--kb-post", default="tsinghua/figgie-neon/e2a-quotes-trades-and-h4")
    ap.add_argument("--predictions", default="")
    a = ap.parse_args()

    if a.pilot:
        train_s, test_s, plug_s = 250_000, 255_000, 258_000
        a.train_games = min(a.train_games, 600)
        a.test_games = min(a.test_games, 200)
        a.plugin_games = min(a.plugin_games, 200)
        a.epochs = min(a.epochs, 12)
        os.environ["COMPUTE_EXPLORATORY"] = "1"
    else:
        train_s, test_s, plug_s = 300_000, 310_000, 320_000

    t0 = time.time()
    out_dir = Path(a.out)
    enc_dir = out_dir / "encoders"
    out_dir.mkdir(parents=True, exist_ok=True)
    enc_dir.mkdir(parents=True, exist_ok=True)

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    track = "tsinghua/figgie-neon/e2a-ablation"
    rs = _init_rsrun(
        track,
        "neon-e2a-pilot" if a.pilot else "neon-e2a-quotes-trades-h4",
        dict(pilot=a.pilot, train_games=a.train_games, test_games=a.test_games, plugin_games=a.plugin_games, epochs=a.epochs),
        out_dir / "rsrun",
        predictions=[p for p in a.predictions.split(",") if p],
        seed=train_s,
        ticket=os.environ.get("COMPUTE_JOB"),
        tags={"rs.title": "Neon-E2a pilot: quotes vs trades & H4 symmetry" if a.pilot else "Neon-E2a confirmatory: quotes vs trades, H4 cross-recorder symmetry & CardCounter audit"},
        links={"post": a.kb_post},
    )

    # ------------------------------------------------------------------
    # PART A: Stream recordings & train encoders (peak RAM < 1.5 GB)
    # ------------------------------------------------------------------
    enc_paths: dict[str, Path] = {}
    enc_train = {}
    rec_plan = [
        ("T_eval", "PPOv2", [
            ("teval_quotes_trades", "opponly", False),
            ("teval_trades_only", "trades_only", False),
            ("teval_quotes_only", "quotes_only", False),
            ("placebo_trades_only", "trades_only", True),
        ]),
        ("T_eval", "Bayesian", [
            ("bayesrec_full85", "full85", False),
            ("bayesrec_opponly", "opponly", False),
        ]),
        ("T_probe", "PPOv2", [
            ("tprobe_quotes_trades", "opponly", False),
            ("tprobe_trades_only", "trades_only", False),
        ]),
        ("T_heldout", "PPOv2", [
            ("theldout_quotes_trades", "opponly", False),
            ("theldout_trades_only", "trades_only", False),
        ]),
    ]
    for tbl, rec_kind, specs in rec_plan:
        print(f"[E2a Part A] Recording {tbl} x rec={rec_kind} ({a.train_games} train)...", flush=True)
        X_tr, y_tr, _, h0_tr, _, _ = record_table(tbl, rec_kind, a.ckpt, train_s, a.train_games, a.workers)
        for ename, mk, pl in specs:
            ep = enc_dir / f"{ename}.pt"
            enc_train[ename] = train_masked_gru(
                ename, X_tr, y_tr, h0_tr, ep, mask_kind=mk, placebo=pl, epochs=a.epochs, device=dev,
                rs_parent_dir=None if a.pilot else out_dir, kb_post=a.kb_post, track=track,
            )
            enc_paths[ename] = ep
            print(f"  done {ename}: best_ep={enc_train[ename]['best_epoch']} val={enc_train[ename]['best_val_loss']} {enc_train[ename]['last']}", flush=True)
        del X_tr, y_tr, h0_tr
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # PART B: Open-loop MI curves & CardCounter MI anomaly audit
    # ------------------------------------------------------------------
    cc_audit = {}
    openloop = {}
    table_encs = {
        "T_eval": ["teval_quotes_trades", "teval_trades_only", "teval_quotes_only", "bayesrec_full85", "bayesrec_opponly", "placebo_trades_only"],
        "T_probe": ["tprobe_quotes_trades", "tprobe_trades_only", "placebo_trades_only"],
        "T_heldout": ["theldout_quotes_trades", "theldout_trades_only", "placebo_trades_only"],
    }
    for tbl in ALL_TABLES:
        print(f"[E2a Part B] Test & CardCounter audit on {tbl} ({a.test_games} games)...", flush=True)
        X_te, y_te, gsizes, h0_te, cl_te, lb_viol = record_table(tbl, "PPOv2", a.ckpt, test_s, a.test_games, a.workers)
        cc_audit[tbl] = audit_card_counter(X_te, y_te, gsizes, h0_te, cl_te, lb_viol)
        p_cc_seq = X_te[:, :, 45:49].astype(np.float64)
        p_hand_seq = np.repeat(np.array([goal_posterior(h) for h in h0_te], dtype=np.float64)[:, None, :], X_te.shape[1], axis=1)
        cc_curve = eval_probs_by_tick(p_cc_seq, y_te)
        hand_curve = eval_probs_by_tick(p_hand_seq, y_te)
        openloop[tbl] = {
            "hand_only": hand_curve,
            "card_count": cc_curve,
            "encoders": {},
            "delta_mi_over_hand": {},
            "delta_mi_over_cc": {},
        }
        for ename in table_encs[tbl]:
            ev = eval_openloop_masked(enc_paths[ename], X_te, y_te, h0_te, device=dev)
            openloop[tbl]["encoders"][ename] = ev
            openloop[tbl]["delta_mi_over_hand"][ename] = {
                str(tk): round(ev[str(tk)]["mi_bits"] - hand_curve[str(tk)]["mi_bits"], 4) for tk in CHECK_TICKS
            }
            openloop[tbl]["delta_mi_over_cc"][ename] = {
                str(tk): round(ev[str(tk)]["mi_bits"] - cc_curve[str(tk)]["mi_bits"], 4) for tk in CHECK_TICKS
            }
            if rs is not None:
                for tk in CHECK_TICKS:
                    rs.log({f"eval/info_{tbl}_{ename}_mi": ev[str(tk)]["mi_bits"]}, step=tk)
        print(f"  {tbl} CC audit: {json.dumps(cc_audit[tbl])}", flush=True)
        del X_te, y_te, gsizes, h0_te, cl_te, p_cc_seq, p_hand_seq
        gc.collect()

    # ------------------------------------------------------------------
    # PART C: Plug-in CRN evaluation (quotes vs trades + H4 symmetry)
    # ------------------------------------------------------------------
    plug_deals = list(range(plug_s, plug_s + a.plugin_games))
    plugin = {}
    eval_matrix = [
        ("T_eval", "PPOv2", ["hand_only", "card_count", "placebo_trades_only", "teval_quotes_only", "teval_trades_only", "teval_quotes_trades", "bayesrec_full85", "bayesrec_opponly"]),
        ("T_eval", "Bayesian", ["hand_only", "card_count", "placebo_trades_only", "teval_trades_only", "bayesrec_full85", "bayesrec_opponly"]),
        ("T_eval", "AdaptiveMM", ["hand_only", "card_count", "placebo_trades_only", "teval_trades_only", "bayesrec_full85", "bayesrec_opponly"]),
        ("T_probe", "PPOv2", ["hand_only", "card_count", "placebo_trades_only", "tprobe_trades_only", "tprobe_quotes_trades"]),
        ("T_heldout", "PPOv2", ["hand_only", "card_count", "placebo_trades_only", "theldout_trades_only", "theldout_quotes_trades"]),
        ("T_heldout", "AdaptiveMM", ["hand_only", "card_count", "placebo_trades_only", "theldout_trades_only", "theldout_quotes_trades"]),
    ]
    with Pool(a.workers) as pool:
        for tbl, actor, arm_names in eval_matrix:
            print(f"[E2a Part C] Plug-in {tbl} x {actor} ({len(arm_names)} arms x {a.plugin_games} deals)...", flush=True)
            arm_prof = {}
            arm_out = {}
            for an in arm_names:
                ep = None if an in ("hand_only", "card_count") else str(enc_paths[an])
                jobs = [(actor, tbl, an, ep, d, a.ckpt) for d in plug_deals]
                rows = pool.map(_plugin_worker, jobs)
                prof = np.array([r["profit"] for r in rows], dtype=np.float64)
                goals = np.array([r["goal"] for r in rows], dtype=np.int64)
                b_by_tick = {tk: np.array([r["beliefs"][tk] for r in rows], dtype=np.float64) for tk in CHECK_TICKS if tk in rows[0].get("beliefs", {})}
                cl_s = score_belief_log(goals, b_by_tick) if b_by_tick else {}
                arm_prof[an] = prof
                arm_out[an] = dict(profit=round(float(prof.mean()), 3), profit_ci90=boot_ci90(prof), closed_loop_belief=cl_s)
            base_hand = arm_prof["hand_only"]
            base_cc = arm_prof["card_count"]
            for an in arm_names:
                d_h = arm_prof[an] - base_hand
                d_c = arm_prof[an] - base_cc
                arm_out[an]["gain_vs_hand"] = round(float(d_h.mean()), 3)
                arm_out[an]["gain_vs_hand_ci90"] = boot_ci90(d_h)
                arm_out[an]["gain_vs_cc"] = round(float(d_c.mean()), 3)
                arm_out[an]["gain_vs_cc_ci90"] = boot_ci90(d_c)
                if an not in ("hand_only", "card_count") and an in openloop[tbl]["encoders"]:
                    ol = openloop[tbl]["encoders"][an]
                    cl = arm_out[an]["closed_loop_belief"]
                    arm_out[an]["shift_t120_mi_bits"] = round(cl["120"]["mi_bits"] - ol["120"]["mi_bits"], 4)
                    arm_out[an]["shift_t239_mi_bits"] = round(cl["239"]["mi_bits"] - ol["239"]["mi_bits"], 4)
            contrasts = {}
            d_cc_h = arm_prof["card_count"] - arm_prof["hand_only"]
            contrasts["card_count_minus_hand"] = dict(value=round(float(d_cc_h.mean()), 3), ci90=boot_ci90(d_cc_h))
            if "bayesrec_opponly" in arm_prof and "bayesrec_full85" in arm_prof:
                d_sym = arm_prof["bayesrec_opponly"] - arm_prof["bayesrec_full85"]
                contrasts["bayesrec_opponly_minus_full85"] = dict(value=round(float(d_sym.mean()), 3), ci90=boot_ci90(d_sym))
            if "teval_quotes_trades" in arm_prof and "teval_trades_only" in arm_prof:
                d_qt = arm_prof["teval_quotes_trades"] - arm_prof["teval_trades_only"]
                contrasts["quotes_trades_minus_trades_only"] = dict(value=round(float(d_qt.mean()), 3), ci90=boot_ci90(d_qt))
            plugin.setdefault(tbl, {})[actor] = dict(arms=arm_out, contrasts=contrasts)
            print("  (vs hand) " + " | ".join(f"{an}={arm_out[an]['gain_vs_hand']:+.2f}" for an in arm_names), flush=True)

    # Clean separated placebo gates vs exact calibrated hand_only prior (Demis/Feynman refinement #3)
    placebo_mi_vals = [
        openloop[tbl]["delta_mi_over_hand"]["placebo_trades_only"][str(tk)]
        for tbl in ALL_TABLES for tk in CHECK_TICKS
    ]
    placebo_pos_mi = round(max(placebo_mi_vals), 4)
    placebo_min_mi = round(min(placebo_mi_vals), 4)
    placebo_usd_vals = [plugin[tbl][act]["arms"]["placebo_trades_only"]["gain_vs_hand"] for tbl in plugin for act in plugin[tbl]]
    placebo_max_abs_usd = round(max(abs(x) for x in placebo_usd_vals), 3)
    placebo_leakage_ok = bool(placebo_pos_mi <= 0.02)
    placebo_profit_ok = bool(placebo_max_abs_usd <= 2.0)

    from provenance import flag_exploratory, provenance

    prov = provenance(script="scripts/neon_e2a_ablation.py")
    evaluator_stamp = f"neon_e2a_ablation@{prov['code_commit'][:12]}"

    bindings = dict(
        evaluator=evaluator_stamp,
        # Quotes vs Trades decomposition (over exact hand_only prior)
        teval_trades_only_t120_delta_mi=openloop["T_eval"]["delta_mi_over_hand"]["teval_trades_only"]["120"],
        teval_quotes_only_t120_delta_mi=openloop["T_eval"]["delta_mi_over_hand"]["teval_quotes_only"]["120"],
        teval_quotes_trades_t120_delta_mi=openloop["T_eval"]["delta_mi_over_hand"]["teval_quotes_trades"]["120"],
        teval_ppo_trades_only_gain=plugin["T_eval"]["PPOv2"]["arms"]["teval_trades_only"]["gain_vs_hand"],
        teval_ppo_quotes_only_gain=plugin["T_eval"]["PPOv2"]["arms"]["teval_quotes_only"]["gain_vs_hand"],
        teval_ppo_quotes_trades_gain=plugin["T_eval"]["PPOv2"]["arms"]["teval_quotes_trades"]["gain_vs_hand"],
        teval_ppo_trades_only_gain_vs_cc=plugin["T_eval"]["PPOv2"]["arms"]["teval_trades_only"]["gain_vs_cc"],
        teval_ppo_quotes_trades_gain_vs_cc=plugin["T_eval"]["PPOv2"]["arms"]["teval_quotes_trades"]["gain_vs_cc"],
        teval_ppo_cc_minus_hand=plugin["T_eval"]["PPOv2"]["contrasts"]["card_count_minus_hand"]["value"],
        tprobe_ppo_trades_only_gain=plugin["T_probe"]["PPOv2"]["arms"]["tprobe_trades_only"]["gain_vs_hand"],
        theldout_ppo_trades_only_gain=plugin["T_heldout"]["PPOv2"]["arms"]["theldout_trades_only"]["gain_vs_hand"],
        theldout_ppo_quotes_trades_gain=plugin["T_heldout"]["PPOv2"]["arms"]["theldout_quotes_trades"]["gain_vs_hand"],
        # Cross-recorder H4 symmetry (Bayesian recorder -> PPOv2 / AdaptiveMM)
        bayesrec_full85_on_ppo_gain=plugin["T_eval"]["PPOv2"]["arms"]["bayesrec_full85"]["gain_vs_hand"],
        bayesrec_opponly_on_ppo_gain=plugin["T_eval"]["PPOv2"]["arms"]["bayesrec_opponly"]["gain_vs_hand"],
        bayesrec_h4_rescue_on_ppo=plugin["T_eval"]["PPOv2"]["contrasts"]["bayesrec_opponly_minus_full85"]["value"],
        bayesrec_h4_rescue_on_amm=plugin["T_eval"]["AdaptiveMM"]["contrasts"]["bayesrec_opponly_minus_full85"]["value"],
        # CardCounter anomaly audit
        cc_lb_violations_total=sum(cc_audit[t]["lb_violations"] for t in ALL_TABLES),
        cc_teval_cat_rate_t239=cc_audit["T_eval"]["catastrophic_p_lt_001_rate_t239"],
        cc_teval_partner_flip_when_cat=cc_audit["T_eval"]["frac_partner_flip_when_cat_t239"],
        # Clean separated placebo metrics (vs exact hand_only prior)
        placebo_max_pos_delta_mi=placebo_pos_mi,
        placebo_min_delta_mi=placebo_min_mi,
        placebo_max_abs_usd=placebo_max_abs_usd,
    )

    summary = dict(
        evaluator=evaluator_stamp,
        pilot=a.pilot,
        seconds=round(time.time() - t0, 1),
        gates=dict(
            placebo_leakage_ok=placebo_leakage_ok,
            placebo_profit_ok=placebo_profit_ok,
            valid=bool(placebo_leakage_ok and placebo_profit_ok),
        ),
        bindings=bindings,
        card_counter_audit=cc_audit,
        encoders_train=enc_train,
        openloop=openloop,
        plugin=plugin,
        _provenance=prov,
    )
    summary = flag_exploratory(summary, always=a.pilot)
    sp = out_dir / "summary.json"
    sp.write_text(json.dumps(summary, indent=2))
    (out_dir / "DONE").write_text(f"{evaluator_stamp}\n")
    if rs is not None:
        rs.artifact(sp)
        rs.finish(summary={k: v for k, v in bindings.items() if isinstance(v, (int, float))})
    print(f"[Neon-E2a] Done in {summary['seconds']}s -> {sp}", flush=True)


if __name__ == "__main__":
    main()
