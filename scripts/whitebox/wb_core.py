"""WhiteBox-style dissection of the T-5894 M2 checkpoints: shared core.

Pure parts (no I/O): checkpoint paths, weight-space variants of a net (ablations, rank truncation, slot groups,
neuron knock-outs), the symbolic structural features of an 85-d observation, and the logit decomposition of an M2
step into actor(z), hyp_c(b) and hyp_w(z, b) per belief slot.

Shell parts: live paired-deal evaluation that seats players exactly like
scripts/neon_e2b_train_eval.py::_eval_table_worker (same seeds, same deals), so the intact variant reproduces the
sealed result.json profits deal for deal under torch 2.6.0 (checked: T_eval, T_heldout, T_clean, T_clean_rs).
"""
from __future__ import annotations

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

SYNC = Path(os.environ.get("WB_SYNC", "/home/nicholas/compute-sync/geoff"))
SEED_DIR = {301: "6af0b5a3", 303: "d3bc4a08", 305: "dc9d7493", 307: "cd096d39"}
SEEDS = (301, 303, 305, 307)
M2_IDX = list(range(45, 57)) + list(range(65, 69))
SLOT_GROUPS = {"P_goal": [0, 1, 2, 3], "eb_buy": [4, 5, 6, 7], "eb_sell": [8, 9, 10, 11], "lift_opp": [12, 13, 14, 15]}
SLOT_NAMES = [f"{g}[{s}]" for g in SLOT_GROUPS for s in "SCHD"]
OUT = ROOT / "results/t5894/whitebox"
PPO_REF = str(ROOT / "checkpoints/ppo_v2.pt")
N_A = 257


def ckpt(arm: str, hidden: int, seed: int) -> str:
    return str(SYNC / SEED_DIR[seed] / "confirm_tclean" / f"{arm}_h{hidden}_s{seed}" / "final.pt")


def sealed(arm: str, hidden: int, seed: int) -> dict:
    return json.loads((Path(ckpt(arm, hidden, seed)).parent / "result.json").read_text())


def open_states(path) -> dict:
    """Recorded states as read-only memory maps (never loaded whole: each file is 0.6 GB). An .npz is unpacked once
    into a sibling directory of .npy members (npz members cannot be memory-mapped), then every key is np.load(mmap)."""
    import zipfile
    path = Path(path)
    d = path.with_suffix("")
    if path.suffix == ".npz" and not (d / ".done").exists():
        d.mkdir(exist_ok=True)
        with zipfile.ZipFile(path) as z:
            z.extractall(d)                                   # streamed copy of the .npy members, O(1) RAM
        (d / ".done").touch()
    return {f.stem: np.load(f, mmap_mode="r") for f in sorted(d.glob("*.npy"))}


def eval_deals(seed: int, n: int = 1000) -> list[int]:
    """The sealed confirm block (scripts/t5894_ladder.py::eval_deals, block confirm)."""
    base = 600_000 + 10_000 * (seed % 100)
    return list(range(base, base + n))


def fit_deals(seed: int, n: int) -> list[int]:
    """Disjoint block for collecting states to fit surrogates (never used for live evaluation)."""
    base = 900_000 + 10_000 * (seed % 100)
    return list(range(base, base + n))


# ---------------------------------------------------------------- action families (pure)
def action_family() -> dict[str, np.ndarray]:
    a = np.arange(N_A)
    fam = {"pass": a == 0, "bid": (a >= 1) & (a <= 120), "ask": (a >= 121) & (a <= 240),
           "cancel": (a >= 241) & (a <= 248), "lift": (a >= 249) & (a <= 252), "hit": (a >= 253) & (a <= 256)}
    return fam


def action_suit() -> np.ndarray:
    """Suit of each action (-1 for pass)."""
    s = np.full(N_A, -1)
    s[1:121] = (np.arange(120)) // 30
    s[121:241] = (np.arange(120)) // 30
    s[241:257] = np.arange(16) % 4
    return s


def action_price() -> np.ndarray:
    p = np.zeros(N_A, int)
    p[1:121] = np.arange(120) % 30 + 1
    p[121:241] = np.arange(120) % 30 + 1
    return p


# ---------------------------------------------------------------- weight-space variants (pure)
def variant_state(sd: dict, spec: str, hidden: int, aux: dict | None = None) -> dict:
    """A modified copy of an M2 state dict. spec:
      intact | no_hyp_w | no_hyp_c | no_hyper | rank:<r> | slot:<group> (zero that group's hyp_w rows)
      neur_top:<k> / neur_rand:<k> (zero the k z-units' columns of hyp_w; ranking in aux['neuron_rank'])
      graft:<name> (no_hyp_w; the symbolic head is added in the net wrapper)"""
    sd = {k: v.clone() for k, v in sd.items()}
    if spec == "intact":
        return sd
    if spec.startswith("mean_") or spec.startswith("m:") or spec.startswith("mgraft:"):
        return mean_variant(sd, spec, aux)
    W = sd["hyp_w.weight"]                                   # [16 * 257, H], row k*257 + a
    if spec in ("no_hyp_w", "no_hyper") or spec.startswith("graft:"):
        sd["hyp_w.weight"] = torch.zeros_like(W)
    if spec in ("no_hyp_c", "no_hyper"):
        sd["hyp_c.weight"] = torch.zeros_like(sd["hyp_c.weight"])
        sd["hyp_c.bias"] = torch.zeros_like(sd["hyp_c.bias"])
    if spec.startswith("rank:"):
        r = int(spec.split(":")[1])
        U, S, Vh = torch.linalg.svd(W.double(), full_matrices=False)
        sd["hyp_w.weight"] = ((U[:, :r] * S[:r]) @ Vh[:r]).to(W.dtype)
    if spec.startswith("slot:"):
        W = W.view(16, N_A, -1).clone()
        W[SLOT_GROUPS[spec.split(":")[1]]] = 0
        sd["hyp_w.weight"] = W.view(16 * N_A, -1)
    if spec.startswith("neur_"):
        kind, k = spec.split(":")
        rank = aux["neuron_rank"] if kind == "neur_top" else aux["neuron_rand"]
        W = W.clone()
        W[:, list(rank[: int(k)])] = 0
        sd["hyp_w.weight"] = W
    return sd


def mean_variant(sd: dict, spec: str, aux: dict) -> dict:
    """Mean ablations: the removed part of the bilinear term sees the mean belief b_bar instead of b, so only its
    belief-dependence is cut. sum_k b_bar_k W_k z is linear in z and is folded exactly into actor.weight; for hyp_c,
    hyp_c(b_bar) goes into hyp_c.bias. Specs:
      mean_hyp_w | mean_hyp_c | mean_hyper
      m:rank:<r>       keep the rank-r SVD truncation of hyp_w belief-dependent, the rest at b_bar
      m:slot:<group>   that slot group's rows at b_bar
      m:neur_top:<k>, m:neur_rand:<k>   those z-units' columns of hyp_w at b_bar
      mgraft:<name>    mean_hyp_w; the fitted symbolic head (belief-dependent part) is added by build_net"""
    bb = torch.as_tensor(np.asarray(aux["b_bar"]), dtype=torch.float64)
    W = sd["hyp_w.weight"].double().view(16, N_A, -1)
    removed = torch.zeros_like(W)                            # the part of W that is set to b_bar
    if spec in ("mean_hyp_w", "mean_hyper") or spec.startswith("mgraft:"):
        removed = W.clone()
    elif spec.startswith("m:rank:"):
        r = int(spec.split(":")[2])
        U, S, Vh = torch.linalg.svd(W.reshape(16 * N_A, -1), full_matrices=False)
        removed = W - ((U[:, :r] * S[:r]) @ Vh[:r]).view_as(W)
    elif spec.startswith("m:slot:"):
        ix = SLOT_GROUPS[spec.split(":")[2]]
        removed[ix] = W[ix]
    elif spec.startswith("m:neur_"):
        _, kind, k = spec.split(":")
        rank = aux["neuron_rank"] if kind == "neur_top" else aux["neuron_rand"]
        cols = list(rank[: int(k)])
        removed[:, :, cols] = W[:, :, cols]
    elif spec != "mean_hyp_c":
        raise ValueError(spec)
    sd["actor.weight"] = (sd["actor.weight"].double() + torch.einsum("k,kaj->aj", bb, removed)).float()
    sd["hyp_w.weight"] = (W - removed).reshape(16 * N_A, -1).float()
    if spec in ("mean_hyp_c", "mean_hyper"):
        C = sd["hyp_c.weight"].double()
        sd["hyp_c.bias"] = (sd["hyp_c.bias"].double() + C @ bb).float()
        sd["hyp_c.weight"] = torch.zeros_like(sd["hyp_c.weight"])
    return sd


# ---------------------------------------------------------------- symbolic structural features (pure, torch)
PHASES = 6


def state_vars(x: torch.Tensor) -> dict[str, torch.Tensor]:
    """Interpretable game-state variables from the 85-d observation x [..., 85] (layout: figgie/rl/features.py)."""
    hand = x[..., 0:4] * 10
    cash = x[..., 8] * 350
    bids = x[..., 12:28].unflatten(-1, (4, 4)) * 30           # [.., player(own first), suit]
    asks = x[..., 28:44].unflatten(-1, (4, 4)) * 30
    t = x[..., 44]
    p = x[..., 45:49]
    ext_bid = bids[..., 1:, :].amax(-2)
    a = asks[..., 1:, :]
    ext_ask = torch.where(a > 0, a, torch.full_like(a, 99)).amin(-2)
    has_ask = (ext_ask < 99).float()
    ext_ask = torch.where(has_ask > 0, ext_ask, torch.zeros_like(ext_ask))
    has_bid = (ext_bid > 0).float()
    spread = torch.where((has_ask * has_bid) > 0, ext_ask - ext_bid, torch.zeros_like(ext_ask))
    ps = p.sort(-1, descending=True).values
    ent = -(p.clamp_min(1e-6) * p.clamp_min(1e-6).log()).sum(-1)
    lead = hand - hand.amax(-1, keepdim=True)                  # own inventory gap to own largest suit
    return dict(hand=hand, cash=cash, own_bid=bids[..., 0, :], own_ask=asks[..., 0, :], ext_bid=ext_bid,
                ext_ask=ext_ask, has_ask=has_ask, has_bid=has_bid, spread=spread, t=t, margin=ps[..., 0] - ps[..., 1],
                entropy=ent, trades=x[..., 61:65] * 10, last=x[..., 57:61] * 30, lead=lead, p=p)


FAMILIES = ("time", "inventory", "quotes", "confidence", "cash")


def sym_features(x: torch.Tensor, families=FAMILIES, b: torch.Tensor | None = None,
                 plain: torch.Tensor | None = None) -> torch.Tensor:
    """Plain features [1, x] plus, for each family, belief-slot b_k x structural variable products (suit-matched:
    slot k of suit s = k % 4 meets that suit's variables). [..., F]. x is the 85-d flow observation; b defaults to
    its 16 M2 slots (the oracle analysis passes the true goal one-hot tiled over the 4 slot groups), plain to x."""
    if b is None:
        b = x[..., M2_IDX]                                      # [.., 16]
    v = state_vars(x)
    out = [torch.ones_like(x[..., :1]), x if plain is None else plain]
    suit = torch.arange(16) % 4

    def matched(var):                                          # [.., 4] -> [.., 16], slot k takes var[suit(k)]
        return var[..., suit]

    for f in families:
        if f == "time":
            ph = (v["t"] * PHASES).clamp(0, PHASES - 1e-4).floor().long()
            oh = torch.nn.functional.one_hot(ph, PHASES).to(x.dtype)       # [.., 6]
            out.append((b.unsqueeze(-1) * oh.unsqueeze(-2)).flatten(-2))
        elif f == "inventory":
            h = matched(v["hand"])
            out += [b * h / 10, b * (h >= 5).to(x.dtype), b * matched(v["lead"]) / 10]
        elif f == "quotes":
            out += [b * matched(v["ext_ask"]) / 30, b * matched(v["has_ask"]), b * matched(v["ext_bid"]) / 30,
                    b * matched(v["has_bid"]), b * matched(v["own_bid"]) / 30, b * matched(v["own_ask"]) / 30,
                    b * matched(v["spread"]) / 30]
        elif f == "confidence":
            out += [b * v["margin"].unsqueeze(-1), b * v["entropy"].unsqueeze(-1)]
        elif f == "cash":
            out += [b * v["cash"].unsqueeze(-1) / 350]
        elif f.startswith("random"):                           # capacity-matched control: b_k x random x_j
            n = int(f.split(":")[1])
            g = torch.Generator().manual_seed(0)
            kk = torch.randint(0, 16, (n,), generator=g)
            jj = torch.randint(0, 85, (n,), generator=g)
            out.append(b[..., kk] * x[..., jj])
        else:
            raise ValueError(f)
    return torch.cat(out, -1)


def n_sym(families) -> int:
    return sym_features(torch.zeros(1, 85), families).shape[-1]


# ---------------------------------------------------------------- logit decomposition (pure)
@torch.no_grad()
def decompose(net, z: torch.Tensor, x: torch.Tensor) -> dict[str, torch.Tensor]:
    """M2 logits = actor(z) + sum_k b_k (W_k z) + hyp_c(b). Returns actor [N,A], hyp_c [N,A], per_slot [N,16,A]."""
    b = x[..., net.hyper]
    u = net.hyp_w(z).unflatten(-1, (len(net.hyper), -1))
    return dict(actor=net.actor(z), hyp_c=net.hyp_c(b), per_slot=b.unsqueeze(-1) * u)


# ---------------------------------------------------------------- net wrappers
def build_net(arm: str, hidden: int, seed: int, spec: str = "intact", aux: dict | None = None):
    from figgie.rl.policy import ActorCritic
    d = torch.load(ckpt(arm, hidden, seed), map_location="cpu", weights_only=True)
    net = ActorCritic(**d["config"])
    sd = d["state_dict"] if spec == "intact" else variant_state(d["state_dict"], spec, hidden, aux)
    net.load_state_dict(sd)
    net.eval()
    if spec.startswith("graft:") or spec.startswith("mgraft:"):
        g = aux["graft"]                                       # dict(theta [F, A], families, scale)
        theta, fams = torch.as_tensor(g["theta"], dtype=torch.float32), tuple(g["families"])
        orig = net._logits

        def _logits(z, x, _orig=orig):
            return _orig(z, x) + sym_features(x, fams) @ theta
        net._logits = _logits
    return net


# ---------------------------------------------------------------- live evaluation (shell)
_NETS: dict = {}


def _net_cached(key):
    if key not in _NETS:
        torch.set_num_threads(1)
        arm, hidden, seed, spec, aux_path = key
        aux = None
        if aux_path:
            aux = torch.load(aux_path, map_location="cpu", weights_only=False)
        _NETS[key] = build_net(arm, hidden, seed, spec, aux)
    return _NETS[key]


def _worker(job):
    """Same seating and seeds as neon_e2b_train_eval._eval_table_worker."""
    from figgie.agents.registry import make as make_agent
    from figgie.engine import play
    from figgie.rl.neon_belief import TABLES, load_ppo_cached
    from figgie.rl.policy import PolicyAgent
    from neon_e2b_train_eval import seat_table
    key, table, deals = job
    torch.set_num_threads(1)
    os.chdir(ROOT)
    net = _net_cached(key)
    uses_ref = "PPO_REF" in TABLES.get(table.removesuffix("_rs"), [])
    ref = load_ppo_cached(PPO_REF) if uses_ref else None
    out = []
    for g in deals:
        seated = seat_table(table, g)
        ego = seated.index("EGO")
        agents = []
        for i, n in enumerate(seated):
            if n == "EGO":
                agents.append(PolicyAgent(net, deterministic=True, seed=g * 10 + i))
            elif n == "PPO_REF":
                agents.append(PolicyAgent(ref, deterministic=False, seed=g * 10 + i))
            else:
                agents.append(make_agent(n, seed=g * 10 + i))
        res = play(agents, seed=1_000_000 + g)
        out.append((g, float(res.profits[ego])))
    return out


def run_jobs(conds, procs: int, chunk: int = 50):
    """conds: list of (key, table, deals) with key = (arm, hidden, seed, spec, aux_path). Returns
    {(key, table): np.array of per-deal profits, deal-ordered}. One pool for all, chunks interleaved."""
    jobs = []
    for key, table, deals in conds:
        for i in range(0, len(deals), chunk):
            jobs.append((key, table, deals[i:i + chunk]))
    got: dict = {}
    if procs <= 1:                                   # serial: no pool, no child processes
        for job in jobs:
            got.setdefault((job[0], job[1]), []).extend(_worker(job))
    else:
        with Pool(procs, maxtasksperchild=40) as pool:
            for (key, table, _), r in zip(jobs, pool.imap(_worker, jobs)):
                got.setdefault((key, table), []).extend(r)
    return {k: np.array([p for _, p in sorted(v)]) for k, v in got.items()}


def t_ci(d: np.ndarray, conf: float = 0.95) -> tuple[float, float]:
    """Mean and 95% t half-width (pure)."""
    from scipy import stats
    d = np.asarray(d, float)
    n = len(d)
    if n < 2:
        return float(d.mean()), float("nan")
    return float(d.mean()), float(stats.t.ppf(0.5 + conf / 2, n - 1) * d.std(ddof=1) / np.sqrt(n))
