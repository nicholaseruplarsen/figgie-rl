"""Read-only CPU NeuronModelAdapter for sealed T-5894 Figgie M2 (h512, seed 301).

Implements neuron-bundle/v1 live steering & random-direction controls strictly on CPU
without modifying checkpoints and refusing arbitrary sealed evaluation windows.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from figgie.rl.policy import ActorCritic  # noqa: E402

SUITS = ("S", "C", "H", "D")
M2_IDX = list(range(45, 57)) + list(range(65, 69))
SLOT_GROUPS = ("P_goal", "eb_buy", "eb_sell", "lift_opp")
SLOT_NAMES = [f"{g}[{s}]" for g in SLOT_GROUPS for s in SUITS]
N_ACTIONS = 257
GOAL_CARD_VAL = 14.0  # $10 face payoff + ~$4 expected majority bonus weight


def action_names() -> list[str]:
    names = ["pass"]
    for s in SUITS:
        for p in range(1, 31):
            names.append(f"bid_{s}_{p}")
    for s in SUITS:
        for p in range(1, 31):
            names.append(f"ask_{s}_{p}")
    for kind in ("cancel_bid", "cancel_ask", "lift", "hit"):
        for s in SUITS:
            names.append(f"{kind}_{s}")
    assert len(names) == N_ACTIONS
    return names


ACTION_NAMES = action_names()
_BID_S = np.arange(120) // 30
_BID_P = (np.arange(120) % 30) + 1.0
_ASK_S = np.arange(120) // 30
_ASK_P = (np.arange(120) % 30) + 1.0


def _action_values_matrix(x: np.ndarray, goal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-state signed economic value vector v[n, 257] and goal-buy indicator [n, 257].

    Buying/lifting the true goal suit below GOAL_CARD_VAL earns positive edge;
    buying/lifting non-goal suits loses price; selling/hitting non-goal suits earns price.
    """
    n = len(x)
    val = np.zeros((n, N_ACTIONS), dtype=np.float32)
    goal_buy = np.zeros((n, N_ACTIONS), dtype=np.float32)

    suit_val = np.zeros((n, 4), dtype=np.float32)
    suit_val[np.arange(n), goal] = GOAL_CARD_VAL

    # Bids (1..120): passive order weighted 0.25x relative to immediate fills
    val[:, 1:121] = 0.25 * (suit_val[:, _BID_S] - _BID_P[None, :])
    # Asks (121..240)
    val[:, 121:241] = 0.25 * (_ASK_P[None, :] - suit_val[:, _ASK_S])

    # Best external bid/ask from 85-d obs (indices 12:28 bids, 28:44 asks, scaled /30)
    bids = x[:, 12:28].reshape(n, 4, 4) * 30.0
    asks = x[:, 28:44].reshape(n, 4, 4) * 30.0
    ext_bid = bids[:, 1:, :].max(axis=1)
    ext_a_raw = asks[:, 1:, :]
    ext_ask = np.where(ext_a_raw > 0.0, ext_a_raw, 99.0).min(axis=1)
    ext_ask = np.where(ext_ask < 99.0, ext_ask, 0.0)

    # Lift best ask (249..252) & hit best bid (253..256)
    val[:, 249:253] = suit_val - ext_ask
    val[:, 253:257] = ext_bid - suit_val

    for i in range(n):
        g = int(goal[i])
        goal_buy[i, 1 + 30 * g : 1 + 30 * (g + 1)] = 1.0
        goal_buy[i, 249 + g] = 1.0
    return val, goal_buy


def _masked_softmax(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    z = np.where(mask, logits, -1e9)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.where(mask, np.exp(z), 0.0)
    s = np.maximum(e.sum(axis=-1, keepdims=True), 1e-12)
    return e / s


class FiggieM2Adapter:
    """Read-only CPU adapter for sealed T-5894 M2 (h512, seed 301)."""

    LAYER_IDS = ("belief_slots", "gru_core", "m2_hyp_w", "actor_head")

    def __init__(self, bundle_dir: str):
        torch.set_num_threads(1)
        self.dir = os.path.abspath(bundle_dir)
        self.m = json.load(open(os.path.join(self.dir, "manifest.json")))
        self.layer_ix = {lid: i for i, lid in enumerate(self.LAYER_IDS)}

        ckpt_path = os.path.expanduser(self.m["checkpoint_path"])
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
        d = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.net = ActorCritic(**d["config"])
        self.net.load_state_dict(d["state_dict"])
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

        # Pre-extract read-only weight views for fast exact single-step execution
        self._actor_w = self.net.actor.weight.detach()        # [257, 512]
        self._actor_b = self.net.actor.bias.detach()          # [257]
        self._hyp_w = self.net.hyp_w.weight.detach().view(16, N_ACTIONS, -1)  # [16, 257, 512]
        self._hyp_c_w = self.net.hyp_c.weight.detach()        # [257, 16]
        self._hyp_c_b = self.net.hyp_c.bias.detach()          # [257]

        # Load curated non-sealed cases bundle
        cpath = os.path.join(self.dir, "cases.npz")
        data = np.load(cpath, allow_pickle=False)
        self.case_ids: list[str] = [str(s) for s in data["case_id"].tolist()]
        self.regimes_arr: list[str] = [str(s) for s in data["regime"].tolist()]
        self.deals_arr: np.ndarray = data["deal"].astype(np.int64)
        self.ticks_arr: np.ndarray = data["tick"].astype(np.int64)
        self.goals_arr: np.ndarray = data["goal"].astype(np.int64)
        self.x_all: np.ndarray = data["x"].astype(np.float32)
        self.z_prev_all: np.ndarray = data["z_prev"].astype(np.float32)
        self.mask_all: np.ndarray = data["mask"].astype(bool)
        self.is_showcase: np.ndarray = data["is_showcase"].astype(bool)

        self.idx_of: dict[str, int] = {cid: i for i, cid in enumerate(self.case_ids)}
        self.regime_of: dict[str, str] = {cid: self.regimes_arr[i] for i, cid in enumerate(self.case_ids)}

        # Precompute exact base activations & readouts for all curated cases
        with torch.no_grad():
            xt = torch.from_numpy(self.x_all)
            zp = torch.from_numpy(self.z_prev_all)
            e = self.net.enc(xt)
            z = self.net.gru(e, zp)
            b = xt[:, M2_IDX]
            actor_out = self.net.actor(z)
            u_hyp = self.net.hyp_w(z).unflatten(-1, (16, N_ACTIONS))   # [N, 16, 257]
            hyp_c_out = self.net.hyp_c(b)
            logits = actor_out + (b.unsqueeze(-1) * u_hyp).sum(-2) + hyp_c_out

        self._z_base = z.numpy().astype(np.float32)
        self._b_base = b.numpy().astype(np.float32)
        self._actor_base = actor_out.numpy().astype(np.float32)
        self._u_hyp_base = u_hyp.numpy().astype(np.float32)
        self._hyp_c_base = hyp_c_out.numpy().astype(np.float32)
        self._logits_base = logits.numpy().astype(np.float32)

        self._val_mat, self._goal_buy_mat = _action_values_matrix(self.x_all, self.goals_arr)
        self._p_base = _masked_softmax(self._logits_base, self.mask_all)
        masked_base = np.where(self.mask_all, self._logits_base, -1e9)
        self._best_base = masked_base.argmax(axis=-1)

        # Layer activation stats computed strictly over non-showcase fit-block cases
        fit = ~self.is_showcase
        acts_fit = [
            self._b_base[fit],
            self._z_base[fit],
            self._b_base[fit],
            self._logits_base[fit],
        ]
        self.mean = [a.mean(axis=0).astype(np.float32) for a in acts_fit]
        self.std = [(a.std(axis=0) + 1e-6).astype(np.float32) for a in acts_fit]

    def manifest(self) -> dict:
        return self.m

    def list_cases(self, regime: str | None = None, limit: int = 32) -> list[dict]:
        # Default non-showcase cases interleaved across regimes; showcase ticks still addressable by id
        ids = [c for c in self.case_ids if not self.is_showcase[self.idx_of[c]]
               and (not regime or self.regime_of[c] == regime)]
        if not regime:
            regs = self.m.get("regimes", ["T_clean_rs", "T_eval", "T_heldout"])
            by = [[c for c in ids if self.regime_of[c] == r] for r in regs]
            ids = [c for grp in zip(*by) for c in grp]
        out = []
        for c in ids[: max(1, int(limit))]:
            i = self.idx_of[c]
            out.append({
                "case_id": c,
                "regime": self.regime_of[c],
                "title": f"{self.regime_of[c]} · deal {int(self.deals_arr[i])} · tick {int(self.ticks_arr[i])}",
                "deal": int(self.deals_arr[i]),
                "tick": int(self.ticks_arr[i]),
            })
        return out

    def _resolve_indices(self, case_ids: list[str]) -> np.ndarray:
        idx = []
        for c in case_ids:
            if c not in self.idx_of:
                raise ValueError(
                    f"unknown or sealed case_id {c!r}; adapter refuses uncurated/sealed windows. "
                    "Use list_cases() for curated fit-block cases."
                )
            idx.append(self.idx_of[c])
        return np.asarray(idx, dtype=np.int64)

    def _apply_edits_1d(self, arr: np.ndarray, layer_i: int, edits: list[dict],
                        direction: tuple[int, np.ndarray] | None) -> np.ndarray:
        out = arr.copy()
        if direction is not None and direction[0] == layer_i:
            out = out + direction[1][None, :]
        for iv in edits:
            u = int(iv["unit"])
            mode = iv["mode"]
            dose = float(iv.get("dose", 1.0))
            if mode == "add":
                out[:, u] += dose * self.std[layer_i][u]
            elif mode == "scale":
                out[:, u] *= dose
            elif mode == "clamp":
                out[:, u] = dose
            elif mode == "zero":
                out[:, u] = 0.0
            elif mode == "mean":
                out[:, u] = self.mean[layer_i][u]
            else:
                raise ValueError(f"unsupported intervention mode {mode!r}")
        return out

    @torch.no_grad()
    def _run_batch(self, idx: np.ndarray, interventions: list[dict] | None = None,
                   direction: tuple[int, np.ndarray] | None = None):
        by: dict[int, list[dict]] = {}
        for iv in interventions or []:
            lid = iv["layer"]
            if lid not in self.layer_ix:
                raise ValueError(f"unknown layer {lid!r}")
            by.setdefault(self.layer_ix[lid], []).append(iv)

        has_slot = (0 in by) or (direction is not None and direction[0] == 0)
        has_gru = (1 in by) or (direction is not None and direction[0] == 1)
        has_hyp = (2 in by) or (direction is not None and direction[0] == 2)
        has_act = (3 in by) or (direction is not None and direction[0] == 3)

        b_slots = self._b_base[idx]
        if has_slot:
            b_slots = self._apply_edits_1d(b_slots, 0, by.get(0, []), direction)
            x_mod = self.x_all[idx].copy()
            x_mod[:, M2_IDX] = b_slots
            xt = torch.from_numpy(x_mod)
            zp = torch.from_numpy(self.z_prev_all[idx])
            z_np = self.net.gru(self.net.enc(xt), zp).numpy().astype(np.float32)
            hyp_c_np = self.net.hyp_c(torch.from_numpy(b_slots)).numpy().astype(np.float32)
        else:
            z_np = self._z_base[idx]
            hyp_c_np = self._hyp_c_base[idx]

        if has_gru:
            z_np = self._apply_edits_1d(z_np, 1, by.get(1, []), direction)

        if has_slot or has_gru:
            gru_edits = by.get(1, [])
            if (not has_slot) and (direction is None) and len(gru_edits) == 1:
                u = int(gru_edits[0]["unit"])
                dz = (z_np[:, u] - self._z_base[idx, u])  # [N]
                actor_np = self._actor_base[idx] + dz[:, None] * self._actor_w[:, u].numpy()[None, :]
                u_hyp_np = self._u_hyp_base[idx] + dz[:, None, None] * self._hyp_w[:, :, u].numpy()[None, :, :]
            else:
                zt = torch.from_numpy(z_np)
                actor_np = self.net.actor(zt).numpy().astype(np.float32)
                u_hyp_np = self.net.hyp_w(zt).unflatten(-1, (16, N_ACTIONS)).numpy().astype(np.float32)
        else:
            actor_np = self._actor_base[idx]
            u_hyp_np = self._u_hyp_base[idx]

        b_hyp = b_slots
        if has_hyp:
            b_hyp = self._apply_edits_1d(b_hyp, 2, by.get(2, []), direction)

        if has_slot or has_gru or has_hyp:
            logits = actor_np + np.einsum("nk,nka->na", b_hyp, u_hyp_np, optimize=True) + hyp_c_np
        else:
            logits = self._logits_base[idx]

        if has_act:
            logits = self._apply_edits_1d(logits, 3, by.get(3, []), direction)

        return b_slots, z_np, b_hyp, logits

    def _compute_readouts_per_case(self, idx: np.ndarray, logits: np.ndarray) -> dict[str, np.ndarray]:
        mask = self.mask_all[idx]
        p = _masked_softmax(logits, mask)
        pb = self._p_base[idx]

        ev = (p * self._val_mat[idx]).sum(axis=-1)
        p_gb = (p * self._goal_buy_mat[idx]).sum(axis=-1)
        kl = np.where(mask & (pb > 1e-12), pb * (np.log(np.maximum(pb, 1e-12)) - np.log(np.maximum(p, 1e-12))), 0.0).sum(axis=-1)

        # Signed margin of base chosen action over best legal alternative
        n = len(idx)
        chosen = self._best_base[idx]
        ml = np.where(mask, logits, -1e9)
        chosen_l = ml[np.arange(n), chosen]
        ml_other = ml.copy()
        ml_other[np.arange(n), chosen] = -1e9
        runner_up = ml_other.max(axis=-1)
        margin = np.where(runner_up > -1e8, chosen_l - runner_up, 0.0)
        return {
            "goal_ev_proxy": ev.astype(np.float64),
            "chosen_margin": margin.astype(np.float64),
            "policy_kl": kl.astype(np.float64),
            "p_goal_buy": p_gb.astype(np.float64),
        }

    def _render_case(self, i: int, logits_1d: np.ndarray) -> dict:
        x = self.x_all[i]
        mask = self.mask_all[i]
        p = _masked_softmax(logits_1d[None, :], mask[None, :])[0]
        top_a = int(np.argmax(p))
        hand = np.rint(x[0:4] * 10.0).astype(int)
        cash = int(round(float(x[8]) * 350.0))
        post = x[45:49]
        eb_buy = x[49:53]
        g = int(self.goals_arr[i])
        return {
            "case_id": self.case_ids[i],
            "title": (
                f"Deal {int(self.deals_arr[i])} · tick {int(self.ticks_arr[i])} "
                f"(goal {SUITS[g]}) · {ACTION_NAMES[top_a]}"
            ),
            "render_kind": "kv_card",
            "payload": {
                "regime": self.regimes_arr[i],
                "deal / tick": f"{int(self.deals_arr[i])} / {int(self.ticks_arr[i])}",
                "true goal": SUITS[g],
                "hand": " ".join(f"{hand[s]}{SUITS[s]}" for s in range(4)),
                "cash": f"${cash}",
                "P(goal)": ", ".join(f"{SUITS[s]} {post[s]:.2f}" for s in range(4)),
                "eb_buy": ", ".join(f"{SUITS[s]} {eb_buy[s]:+.2f}" for s in range(4)),
                "top action": f"{ACTION_NAMES[top_a]} ({p[top_a]:.2f})",
            },
        }

    def forward(self, case_ids: list[str], interventions: list[dict] | None = None,
                capture_layers: list[str] | None = None,
                direction: tuple[int, np.ndarray] | None = None) -> dict:
        idx = self._resolve_indices(case_ids)
        b_slots, z_np, b_hyp, logits = self._run_batch(idx, interventions, direction)
        per_case = self._compute_readouts_per_case(idx, logits)
        readouts = {k: float(v.mean()) for k, v in per_case.items()}

        # Top shifted actions (mean legal logit delta vs base)
        mask = self.mask_all[idx]
        diff = np.where(mask, logits - self._logits_base[idx], 0.0)
        denom = np.maximum(mask.sum(axis=0), 1)
        shift = diff.sum(axis=0) / denom
        order = np.argsort(-np.abs(shift))[:6]
        top_shifts = [
            {"label": ACTION_NAMES[int(a)], "delta": round(float(shift[a]), 4)}
            for a in order if abs(float(shift[a])) > 1e-6
        ]

        res = {
            "readouts": readouts,
            "top_shifts": top_shifts,
            "rendered_cases": [self._render_case(int(idx[j]), logits[j]) for j in range(min(4, len(idx)))],
        }
        if capture_layers:
            acts_map = {"belief_slots": b_slots, "gru_core": z_np, "m2_hyp_w": b_hyp, "actor_head": logits}
            captured = {}
            for lid in capture_layers:
                if lid not in acts_map:
                    raise ValueError(f"unknown capture layer {lid!r}")
                mu = acts_map[lid].mean(axis=0)
                for u in range(len(mu)):
                    captured[f"{lid}:{u}"] = round(float(mu[u]), 5)
            res["activations"] = captured
        return res

    def random_direction_control(self, layer: str, dose: float, case_ids: list[str], n_dirs: int = 8) -> dict:
        if layer not in self.layer_ix:
            raise ValueError(f"unknown layer {layer!r}")
        li = self.layer_ix[layer]
        idx = self._resolve_indices(case_ids)
        base_r = {k: float(v.mean()) for k, v in self._compute_readouts_per_case(idx, self._logits_base[idx]).items()}
        rng = np.random.default_rng(7)
        scale = float(np.median(self.std[li]))
        n_u = len(self.std[li])
        samples = {k: [] for k in base_r}
        for _ in range(int(n_dirs)):
            d = rng.normal(0.0, 1.0, n_u).astype(np.float32)
            d = d / (float(np.linalg.norm(d)) + 1e-12) * float(dose) * scale
            _, _, _, logits = self._run_batch(idx, None, direction=(li, d))
            r = {k: float(v.mean()) for k, v in self._compute_readouts_per_case(idx, logits).items()}
            for k in base_r:
                samples[k].append(abs(r[k] - base_r[k]))
        return {
            "readouts_mean": {k: float(np.mean(v)) for k, v in samples.items()},
            "readouts_std": {k: float(np.std(v) + 1e-9) for k, v in samples.items()},
            "n_dirs": int(n_dirs),
            "dose": float(dose),
            "readouts_samples": {k: [round(float(x), 6) for x in v] for k, v in samples.items()},
        }


def load_adapter(bundle_dir: str) -> FiggieM2Adapter:
    return FiggieM2Adapter(bundle_dir)
