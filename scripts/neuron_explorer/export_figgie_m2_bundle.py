"""Export neuron-bundle/v1 Pilot #1 for sealed T-5894 Figgie M2 (h512, seed 301).

Strictly single-process, CPU-only, read-only against checkpoints, $0 compute.
Run under bounded RAM/CPU:
  systemd-run --user --scope --quiet --collect --slice=batch.slice \
    -p MemoryMax=2500M -p MemorySwapMax=0 -- nice -n 19 \
    env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    /home/nicholas/.venvs/figgie-cpu/bin/python3 \
    scripts/neuron_explorer/export_figgie_m2_bundle.py
"""
from __future__ import annotations

import datetime
import json
import os
import shutil
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(HERE), str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts/whitebox")):
    if p not in sys.path:
        sys.path.insert(0, p)

from figgie_m2_adapter import (  # noqa: E402
    ACTION_NAMES,
    M2_IDX,
    N_ACTIONS,
    SLOT_NAMES,
    SUITS,
    FiggieM2Adapter,
)
import wb_core as W  # noqa: E402

BUNDLE_ID = "tsinghua-figgie-m2-h512-s301"
OUT_DIR = Path(os.path.expanduser(f"~/.neurath/neuron-bundles/tsinghua/{BUNDLE_ID}"))
STATES_DIR = Path(os.path.expanduser("~/scratch/2026-12-05/wb_states/states_h512_s301"))
CKPT_PATH = W.ckpt("m2_pool", 512, 301)
ENCODER_PATH = str(ROOT / "results/t5894/pool_enc/encoders/pool_quotes_trades.pt")
TRACE_PATH = ROOT / "results/t5894/whitebox/trace.json"
DOSES = (-2, -1, 0, 1, 2)
REGIMES = ("T_clean_rs", "T_eval", "T_heldout")


def pca2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    if vt.shape[0] < 2:
        out = np.zeros((len(x), 2), dtype=np.float64)
        out[:, 0] = (x @ vt[0]) if vt.shape[0] == 1 else np.arange(len(x))
        return out
    return x @ vt[:2].T


def kmeans(x: np.ndarray, k: int, rng: np.random.Generator, iters: int = 30) -> np.ndarray:
    c = x[rng.choice(len(x), k, replace=False)]
    lab = np.zeros(len(x), dtype=int)
    for _ in range(iters):
        lab = ((x[:, None] - c[None]) ** 2).sum(-1).argmin(1)
        c = np.stack([x[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
    return lab


def grid_order(xy: np.ndarray) -> np.ndarray:
    n = len(xy)
    side = int(np.ceil(np.sqrt(n)))
    by_y = np.argsort(xy[:, 1])
    cells = np.zeros(n, dtype=int)
    for r in range(side):
        row = by_y[r * side : (r + 1) * side]
        for c, u in enumerate(row[np.argsort(xy[row, 0])]):
            cells[u] = r * side + c
    return cells


def boot_ci(v: np.ndarray, rng: np.random.Generator, n: int = 200) -> list[float]:
    v = np.asarray(v, dtype=np.float64)
    idx = rng.integers(0, len(v), size=(n, len(v)))
    means = v[idx].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 6), round(float(np.percentile(means, 97.5)), 6)]


@torch.no_grad()
def record_table_deals(net, table: str, deals: list[int]) -> dict[str, np.ndarray]:
    """Replay a handful of deals on CPU (1 thread) to capture (deal, tick, goal, x, z_prev, mask)."""
    from figgie.actions import decode, legal_mask
    from figgie.agents.registry import make as make_agent
    from figgie.engine import play
    from figgie.rl.features import make_featurizer
    from figgie.rl.neon_belief import TABLES, load_ppo_cached
    from figgie.rl.policy import PolicyAgent
    from neon_e2b_train_eval import seat_table

    os.chdir(ROOT)
    uses_ref = "PPO_REF" in TABLES.get(table.removesuffix("_rs"), [])
    ref = load_ppo_cached(W.PPO_REF) if uses_ref else None
    rows = {k: [] for k in ("deal", "tick", "goal", "x", "z_prev", "mask")}

    class Rec:
        name = "M2rec"

        def reset(self, obs):
            self.feat = make_featurizer(net.config["feat"])(obs)
            self.h = net.init_state(1)

        @torch.no_grad()
        def act(self, obs):
            x = torch.from_numpy(self.feat(obs)).unsqueeze(0)
            m = torch.from_numpy(legal_mask(obs)).unsqueeze(0)
            h_prev = self.h[0].numpy().copy()
            logits, _, self.h = net.step(x, self.h, m)
            a_i = int(logits.argmax(-1))
            rows["deal"].append(self.g)
            rows["tick"].append(obs.tick)
            rows["goal"].append(obs.game.goal)
            rows["x"].append(x[0].numpy().copy())
            rows["z_prev"].append(h_prev)
            rows["mask"].append(m[0].numpy().copy())
            return decode(a_i)

    for g in deals:
        seated = seat_table(table, g)
        agents = []
        for i, n in enumerate(seated):
            if n == "EGO":
                r = Rec()
                r.g = g
                agents.append(r)
            elif n == "PPO_REF":
                agents.append(PolicyAgent(ref, deterministic=False, seed=g * 10 + i))
            else:
                agents.append(make_agent(n, seed=g * 10 + i))
        play(agents, seed=1_000_000 + g)
    return {
        "deal": np.asarray(rows["deal"], dtype=np.int64),
        "tick": np.asarray(rows["tick"], dtype=np.int64),
        "goal": np.asarray(rows["goal"], dtype=np.int64),
        "x": np.asarray(rows["x"], dtype=np.float32),
        "z_prev": np.asarray(rows["z_prev"], dtype=np.float32),
        "mask": np.asarray(rows["mask"], dtype=bool),
    }


def collect_curated_cases(net) -> dict[str, np.ndarray]:
    """64 fit-block ticks per regime (T_clean_rs, T_eval, T_heldout) + 12 standout deal-610034 ticks."""
    rng = np.random.default_rng(301)
    parts = []

    # 1) T_clean_rs: sample 64 diverse ticks across fit-block deals 910000..910099 from mmap'd states
    st = W.open_states(STATES_DIR)
    n_tot = len(st["tick"])
    # Pick 64 ticks stratified across early/mid/late ticks (t in 20..235)
    valid = np.flatnonzero((st["tick"][:] >= 20) & (st["tick"][:] <= 235) & (st["deal"][:] < 910100))
    chosen = np.sort(rng.choice(valid, size=64, replace=False))
    z_m2 = st["z_m2"]
    ticks_c = st["tick"][chosen]
    deals_c = st["deal"][chosen]
    z_prev_c = np.zeros((64, 512), dtype=np.float32)
    for j, ix in enumerate(chosen):
        if ticks_c[j] > 0 and ix > 0 and st["deal"][ix - 1] == deals_c[j]:
            z_prev_c[j] = np.asarray(z_m2[ix - 1], dtype=np.float32)
    parts.append({
        "case_id": np.array([f"T_clean_rs:{j}" for j in range(64)]),
        "regime": np.array(["T_clean_rs"] * 64),
        "deal": deals_c.astype(np.int64),
        "tick": ticks_c.astype(np.int64),
        "goal": np.asarray(st["goal"][chosen], dtype=np.int64),
        "x": np.asarray(st["x"][chosen], dtype=np.float32),
        "z_prev": z_prev_c,
        "mask": np.asarray(st["mask"][chosen], dtype=bool),
        "is_showcase": np.zeros(64, dtype=bool),
    })

    # 2) T_eval & T_heldout: replay 8 disjoint fit-block deals (910000..910007) each, sample 64 ticks
    fit_8 = W.fit_deals(301, 8)
    for reg in ("T_eval", "T_heldout"):
        rec = record_table_deals(net, reg, fit_8)
        valid = np.flatnonzero((rec["tick"] >= 20) & (rec["tick"] <= 235))
        pick = np.sort(rng.choice(valid, size=64, replace=False))
        parts.append({
            "case_id": np.array([f"{reg}:{j}" for j in range(64)]),
            "regime": np.array([reg] * 64),
            "deal": rec["deal"][pick],
            "tick": rec["tick"][pick],
            "goal": rec["goal"][pick],
            "x": rec["x"][pick],
            "z_prev": rec["z_prev"][pick],
            "mask": rec["mask"][pick],
            "is_showcase": np.zeros(64, dtype=bool),
        })

    # 3) Showcase deal 610034 (published in paper Fig 5c & trace.json): replay once, pick 12 standout ticks
    tr = json.loads(TRACE_PATH.read_text())
    m2_ticks = tr["m2"]["ticks"]
    # Identify milestone + largest belief-lead flip ticks
    flip_scored = []
    for tk in m2_ticks:
        if tk.get("a") != tk.get("a_mean"):
            score = abs(float(tk.get("lead_hyp_w", tk.get("lead_p_goal", 0.0))))
            flip_scored.append((score, int(tk["t"])))
    flip_scored.sort(reverse=True)
    standout_set = {1, 50, 100}
    for _, t in flip_scored:
        standout_set.add(t)
        if len(standout_set) >= 12:
            break
    standout_ticks = sorted(standout_set)[:12]
    rec_sc = record_table_deals(net, "T_clean_rs", [610034])
    sc_idx = [int(np.flatnonzero(rec_sc["tick"] == t)[0]) for t in standout_ticks]
    parts.append({
        "case_id": np.array([f"deal610034:t{t}" for t in standout_ticks]),
        "regime": np.array(["T_clean_rs"] * len(standout_ticks)),
        "deal": rec_sc["deal"][sc_idx],
        "tick": rec_sc["tick"][sc_idx],
        "goal": rec_sc["goal"][sc_idx],
        "x": rec_sc["x"][sc_idx],
        "z_prev": rec_sc["z_prev"][sc_idx],
        "mask": rec_sc["mask"][sc_idx],
        "is_showcase": np.ones(len(standout_ticks), dtype=bool),
    })

    merged = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}
    return merged


def build_connections(adapter: FiggieM2Adapter) -> list[tuple]:
    """Extract feedforward + intra-layer recurrent edges with plain Python float/int types."""
    edges: list[tuple] = []
    net = adapter.net
    std_slot, std_gru, std_hyp, _ = adapter.std
    z_fit = adapter._z_base[~adapter.is_showcase]   # [192, 512]
    b_fit = adapter._b_base[~adapter.is_showcase]   # [192, 16]

    def add_bipartite(src_l: str, dst_l: str, C: np.ndarray, k_src: int, k_dst: int, method: str):
        # C shape: [n_dst, n_src]
        n_dst, n_src = C.shape
        mean_abs = float(np.abs(C).mean()) + 1e-9
        keep: set[tuple[int, int]] = set()
        for s in range(n_src):
            for t in np.argsort(-np.abs(C[:, s]))[:k_src]:
                keep.add((int(s), int(t)))
        for t in range(n_dst):
            for s in np.argsort(-np.abs(C[t, :]))[:k_dst]:
                keep.add((int(s), int(t)))
        for s, t in sorted(keep):
            wv = float(C[t, s])
            if abs(wv) < 1e-9:
                continue
            edges.append((
                str(src_l), int(s), str(dst_l), int(t),
                round(float(wv), 6),
                round(float(abs(wv) / mean_abs), 4),
                int(1 if wv >= 0.0 else -1),
                str(method),
            ))

    # 1) belief_slots (16) -> gru_core (512): linearized Jacobian through enc (2x Tanh MLP) -> GRU candidate gate
    with torch.no_grad():
        xt = torch.from_numpy(adapter.x_all[~adapter.is_showcase])
        h0 = torch.tanh(net.enc[0](xt))
        h1 = torch.tanh(net.enc[2](h0))
        g0 = (1.0 - h0 * h0).mean(0).numpy()     # [512]
        g1 = (1.0 - h1 * h1).mean(0).numpy()     # [512]
    W0_slots = net.enc[0].weight.detach().numpy()[:, M2_IDX]   # [512, 16]
    W1 = net.enc[2].weight.detach().numpy()                    # [512, 512]
    W_in_n = net.gru.weight_ih.detach().numpy()[1024:1536, :]  # [512, 512] candidate gate
    J_slot_gru = W_in_n @ (g1[:, None] * (W1 @ (g0[:, None] * W0_slots)))  # [512, 16]
    add_bipartite("belief_slots", "gru_core", J_slot_gru * std_slot[None, :], 16, 4, "weight_product")

    # 2) belief_slots (16) -> m2_hyp_w (16): direct 1-to-1 gate modulation coupling
    W_hyp = net.hyp_w.weight.detach().numpy().reshape(16, N_ACTIONS, 512)
    # Channel effective RMS norm over fit states
    u_fit = adapter._u_hyp_base[~adapter.is_showcase]  # [192, 16, 257]
    ch_norm = np.sqrt((u_fit ** 2).mean(axis=(0, 2))) * std_slot  # [16]
    mean_ch = float(ch_norm.mean()) + 1e-9
    for k in range(16):
        wv = float(ch_norm[k])
        edges.append((
            "belief_slots", int(k), "m2_hyp_w", int(k),
            round(wv, 6), round(float(abs(wv) / mean_ch), 4), 1, "gate_input",
        ))

    # 3) gru_core (512) -> gru_core (512): intra-layer recurrent_weight from GRU candidate gate W_hh[1024:1536]
    W_hh_n = net.gru.weight_hh.detach().numpy()[1024:1536, :]  # [512, 512]
    C_rec = W_hh_n * std_gru[None, :]
    add_bipartite("gru_core", "gru_core", C_rec, 6, 6, "recurrent_weight")

    # 4) gru_core (512) -> m2_hyp_w (16): signed alignment of each GRU unit with each channel's dominant direction
    # For each channel k, take mean(b_k) * top-singular logit readout direction u_k^T W_{hyp,k,:,j} * std(z_j)
    C_gru_hyp = np.zeros((16, 512), dtype=np.float64)
    for k in range(16):
        # Project W_hyp[k] [257, 512] onto its top left singular vector (dominant action direction)
        U_k, S_k, Vh_k = np.linalg.svd(W_hyp[k], full_matrices=False)
        C_gru_hyp[k] = (S_k[0] * Vh_k[0]) * std_gru * (float(std_slot[k]) + 1e-6)
    add_bipartite("gru_core", "m2_hyp_w", C_gru_hyp, 4, 24, "weight_product")

    # 5) gru_core (512) -> actor_head (257): actor.weight + mean-belief folded hyp_w
    b_bar = b_fit.mean(axis=0)  # [16]
    W_eff_actor = net.actor.weight.detach().numpy() + np.einsum("k,kaj->aj", b_bar, W_hyp)
    add_bipartite("gru_core", "actor_head", W_eff_actor * std_gru[None, :], 8, 8, "weight_product")

    # 6) m2_hyp_w (16) -> actor_head (257): exact mean directional action-logit weight E[W_{hyp,k,a} · z] * std(b_k)
    C_hyp_act = u_fit.mean(axis=0).T * std_hyp[None, :]  # [257, 16]
    add_bipartite("m2_hyp_w", "actor_head", C_hyp_act, 16, 4, "weight_product")

    return edges


def main():
    t0 = time.time()
    torch.set_num_threads(1)
    print(f"[export] building {BUNDLE_ID} into {OUT_DIR}", flush=True)

    net = W.build_net("m2_pool", 512, 301)
    cases_dict = collect_curated_cases(net)
    print(f"[export] collected {len(cases_dict['case_id'])} curated cases in {time.time() - t0:.1f}s", flush=True)

    shutil.rmtree(OUT_DIR, ignore_errors=True)
    for sub in ("stats", "cache", "runs"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_DIR / "cases.npz", **cases_dict)

    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    layers = [
        {"id": "belief_slots", "label": "Belief slots (16)", "kind": "slot", "n_units": 16, "order": 0, "unit_names": list(SLOT_NAMES)},
        {"id": "gru_core", "label": "GRU core (512)", "kind": "gru", "n_units": 512, "order": 1},
        {"id": "m2_hyp_w", "label": "M2 hypernet channels (16)", "kind": "hypernet", "n_units": 16, "order": 2, "unit_names": list(SLOT_NAMES)},
        {"id": "actor_head", "label": "Actor logits (257)", "kind": "linear", "n_units": 257, "order": 3, "unit_names": list(ACTION_NAMES)},
    ]
    readouts = [
        {"id": "goal_ev_proxy", "label": "Goal-aligned action EV", "unit": "chips/tick", "higher_is_better": True, "primary": True},
        {"id": "chosen_margin", "label": "Chosen-action logit margin", "unit": "logits", "higher_is_better": None},
        {"id": "policy_kl", "label": "Policy shift KL", "unit": "nats", "higher_is_better": False},
        {"id": "p_goal_buy", "label": "P(buy/bid goal suit)", "unit": "prob", "higher_is_better": True},
    ]
    manifest = {
        "schema": "neuron-bundle/v1",
        "bundle_id": BUNDLE_ID,
        "project": "tsinghua",
        "subproject": "figgie",
        "title": "Figgie M2 Hypernetwork Policy (T-5894 sealed h512, seed 301)",
        "modality": "rl_policy",
        "demo": False,
        "created_at": now,
        "git_sha": "8f4acea",
        "checkpoint_path": CKPT_PATH,
        "encoder_path": ENCODER_PATH,
        "eval_split": "disjoint fit-block deals 910000+ (64 ticks/regime x 3 regimes) + 12 deal-610034 showcase ticks",
        "gear": "pilot-1",
        "adapter_entrypoint": "figgie_m2_adapter:load_adapter",
        "adapter_cwd": str(HERE),
        "adapter_python": "/home/nicholas/.venvs/figgie-cpu/bin/python3",
        "embedding_method": "pca2 of outgoing weights + action-logit lens",
        "regimes": list(REGIMES),
        "inputs": list(SLOT_NAMES) + ["hand_4", "cash", "quotes_32", "tick", "last_prices_4", "trade_counts_4", "order_flow_16"],
        "readouts": readouts,
        "layers": layers,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1))

    # Instantiate the exact live adapter so static stats and live steering agree 100%
    adapter = FiggieM2Adapter(str(OUT_DIR))
    rng = np.random.default_rng(301)

    fit_cases = [c for c in adapter.case_ids if not adapter.is_showcase[adapter.idx_of[c]]]
    fit_idx = adapter._resolve_indices(fit_cases)
    by_regime = {r: [c for c in fit_cases if adapter.regime_of[c] == r] for r in REGIMES}
    by_regime_idx = {r: adapter._resolve_indices(cs) for r, cs in by_regime.items()}
    rids = [r["id"] for r in readouts]
    r0 = rids[0]

    base_per_case = adapter._compute_readouts_per_case(fit_idx, adapter._logits_base[fit_idx])
    base_mean = {k: float(v.mean()) for k, v in base_per_case.items()}
    base_reg = {
        reg: {k: float(v.mean()) for k, v in adapter._compute_readouts_per_case(rix, adapter._logits_base[rix]).items()}
        for reg, rix in by_regime_idx.items()
    }

    # Linearized action-logit lens J[li]: shape [257, n_units]
    W_hyp = net.hyp_w.weight.detach().numpy().reshape(16, N_ACTIONS, 512)
    b_bar = adapter._b_base[fit_idx].mean(axis=0)
    u_fit = adapter._u_hyp_base[fit_idx]
    J_act = np.eye(N_ACTIONS, dtype=np.float32)
    J_hyp = u_fit.mean(axis=0).T.astype(np.float32)                                     # [257, 16]
    J_gru = (net.actor.weight.detach().numpy() + np.einsum("k,kaj->aj", b_bar, W_hyp)).astype(np.float32)  # [257, 512]
    J_slot = (J_hyp + net.hyp_c.weight.detach().numpy()).astype(np.float32)             # [257, 16]
    J_list = [J_slot, J_gru, J_hyp, J_act]

    acts_fit = [
        adapter._b_base[fit_idx],
        adapter._z_base[fit_idx],
        adapter._b_base[fit_idx],
        adapter._logits_base[fit_idx],
    ]

    units_rows: list[dict] = []
    emb_rows: list[dict] = []

    for li, l in enumerate(layers):
        lid = l["id"]
        n_u = l["n_units"]
        h = acts_fit[li]
        t_layer = time.time()

        # Random-direction null control at dose +2.0
        ctrl = adapter.random_direction_control(lid, 2.0, fit_cases, n_dirs=16)

        # Outgoing weight + lens coordinates for 2D PCA embedding and write_order grid
        J = J_list[li]
        feat_for_pca = (J * (adapter.std[li][None, :])).T  # [n_u, 257]
        xy = pca2(feat_for_pca)
        cells = grid_order(xy)
        lab = kmeans(xy, min(6, n_u), rng)

        for u in range(n_u):
            col = h[:, u]
            row: dict = {
                "layer_id": lid,
                "unit_id": int(u),
                "write_order": int(cells[u]),
                "act_mean": round(float(col.mean()), 5),
                "act_std": round(float(col.std()), 5),
                "act_sparsity": round(float((np.abs(col) < 1e-6).mean()), 4),
                "act_p99": round(float(np.percentile(col, 99)), 5),
            }

            # Exact zero & mean ablations with per-case bootstrap CI95
            pc_zero = None
            for mode, key in (("zero", "ablation_zero"), ("mean", "ablation_mean")):
                iv = [{"layer": lid, "unit": u, "mode": mode, "dose": 0.0}]
                _, _, _, logits = adapter._run_batch(fit_idx, iv)
                pc = adapter._compute_readouts_per_case(fit_idx, logits)
                if mode == "zero":
                    pc_zero = pc
                row[key] = {}
                for rid in rids:
                    delta_vec = pc[rid] - base_per_case[rid]
                    row[key][rid] = {
                        "mean": round(float(delta_vec.mean()), 6),
                        "ci95": boot_ci(delta_vec, rng),
                    }

            # Steer sweep across doses -2, -1, 0, 1, 2
            sweep = {}
            for dose in DOSES:
                if dose == 0:
                    sweep["0"] = {rid: 0.0 for rid in rids}
                else:
                    iv = [{"layer": lid, "unit": u, "mode": "add", "dose": float(dose)}]
                    _, _, _, logits = adapter._run_batch(fit_idx, iv)
                    pc = adapter._compute_readouts_per_case(fit_idx, logits)
                    sweep[str(dose)] = {rid: round(float(pc[rid].mean()) - base_mean[rid], 6) for rid in rids}
            row["steer_sweep"] = sweep

            eff = abs(sweep["2"][r0])
            row["null_z"] = round((eff - ctrl["readouts_mean"][r0]) / ctrl["readouts_std"][r0], 3)
            row["null_pct"] = round(float(np.mean([eff > s for s in ctrl["readouts_samples"][r0]])), 3)

            # Regime deltas (zero ablation per regime, reusing pc_zero)
            rd = {}
            for reg in REGIMES:
                rmask = np.array([adapter.regime_of[c] == reg for c in fit_cases])
                rd[reg] = {rid: round(float(pc_zero[rid][rmask].mean()) - base_reg[reg][rid], 6) for rid in rids}
            row["regime_deltas"] = rd

            # Lens (top positive/negative Figgie actions)
            eff_out = J[:, u] * float(adapter.std[li][u])
            order = np.argsort(-eff_out)
            row["lens_pos"] = [
                {"label": ACTION_NAMES[int(k)], "score": round(float(eff_out[k]), 4)}
                for k in order[:5] if eff_out[k] > 1e-6
            ]
            row["lens_neg"] = [
                {"label": ACTION_NAMES[int(k)], "score": round(float(eff_out[k]), 4)}
                for k in order[::-1][:5] if eff_out[k] < -1e-6
            ]

            if l.get("unit_names"):
                row["label"] = l["unit_names"][u]
            else:
                top = row["lens_pos"][:1] + row["lens_neg"][:1]
                row["label"] = " / ".join(("+" if e["score"] > 0 else "−") + e["label"] for e in top) or f"gru_{u}"

            units_rows.append(row)
            emb_rows.append({
                "layer_id": lid,
                "unit_id": int(u),
                "x": round(float(xy[u, 0]), 5),
                "y": round(float(xy[u, 1]), 5),
                "cluster_id": int(lab[u]),
            })
        print(f"[export] layer {lid} ({n_u} units) done in {time.time() - t_layer:.1f}s", flush=True)

    with open(OUT_DIR / "stats" / "units.jsonl", "w") as f:
        for r in units_rows:
            f.write(json.dumps(r) + "\n")
    with open(OUT_DIR / "cache" / "embeddings.jsonl", "w") as f:
        for r in emb_rows:
            f.write(json.dumps(r) + "\n")

    # Connection web sqlite
    edges = build_connections(adapter)
    db_path = OUT_DIR / "cache" / "connections.sqlite"
    con = sqlite3.connect(str(db_path))
    con.execute("CREATE TABLE edges(src_layer TEXT, src_unit INT, dst_layer TEXT, dst_unit INT, "
                "weight REAL, lift REAL, sign INT, method TEXT)")
    con.executemany("INSERT INTO edges VALUES (?,?,?,?,?,?,?,?)", edges)
    con.execute("CREATE INDEX edges_src ON edges(src_layer, src_unit, lift DESC)")
    con.execute("CREATE INDEX edges_dst ON edges(dst_layer, dst_unit, lift DESC)")
    con.commit()
    con.close()
    print(f"[export] wrote {len(edges)} edges to connections.sqlite", flush=True)

    # Curated examples: 12 showcase ticks from deal 610034 + 8 per regime (36 total)
    top_gru_units = sorted(
        (u for u in units_rows if u["layer_id"] == "gru_core"),
        key=lambda u: -abs(u["ablation_zero"][r0]["mean"]),
    )[:32]
    top_gru_ids = [int(u["unit_id"]) for u in top_gru_units]
    steer_units = [
        ("m2_hyp_w", int(max((u for u in units_rows if u["layer_id"] == "m2_hyp_w"),
                             key=lambda u: abs(u["steer_sweep"]["2"][r0]))["unit_id"])),
        ("gru_core", top_gru_ids[0]),
        ("belief_slots", int(max((u for u in units_rows if u["layer_id"] == "belief_slots"),
                                 key=lambda u: abs(u["steer_sweep"]["2"][r0]))["unit_id"])),
    ]

    showcase_ids = [c for c in adapter.case_ids if adapter.is_showcase[adapter.idx_of[c]]]
    ex_ids = list(showcase_ids)
    for reg in REGIMES:
        ex_ids.extend(by_regime[reg][:8])

    examples_rows = []
    for cid in ex_ids:
        i = adapter.idx_of[cid]
        r_base = adapter.forward([cid])
        rc = r_base["rendered_cases"][0]
        acts_kv = {}
        for k in range(16):
            acts_kv[f"belief_slots:{k}"] = round(float(adapter._b_base[i, k]), 4)
            acts_kv[f"m2_hyp_w:{k}"] = round(float(adapter._b_base[i, k]), 4)
        for u in top_gru_ids:
            acts_kv[f"gru_core:{u}"] = round(float(adapter._z_base[i, u]), 4)
        steered_by_unit = {}
        for lid, uid in steer_units:
            sw = {}
            for dose in DOSES:
                if dose == 0:
                    sw["0"] = {rid: 0.0 for rid in rids}
                else:
                    rr = adapter.forward([cid], [{"layer": lid, "unit": uid, "mode": "add", "dose": float(dose)}])["readouts"]
                    sw[str(dose)] = {rid: round(rr[rid] - r_base["readouts"][rid], 5) for rid in rids}
            steered_by_unit[f"{lid}:{uid}"] = sw
        payload = dict(rc["payload"])
        if adapter.is_showcase[i]:
            payload["note"] = "Paper Fig 5c showcase (M2 +357, slot_pool +12, ablated -6, oracle +389)"
        examples_rows.append({
            "example_id": cid,
            "regime": adapter.regime_of[cid],
            "title": rc["title"],
            "render_kind": rc["render_kind"],
            "payload": payload,
            "unit_activations": acts_kv,
            "steered_readouts": steered_by_unit,
        })

    with open(OUT_DIR / "runs" / "examples.jsonl", "w") as f:
        for e in examples_rows:
            f.write(json.dumps(e) + "\n")

    print(
        f"[export] DONE in {time.time() - t0:.1f}s: "
        f"{len(units_rows)} units, {len(edges)} edges, {len(examples_rows)} examples, "
        f"base={base_mean}",
        flush=True,
    )


if __name__ == "__main__":
    main()
