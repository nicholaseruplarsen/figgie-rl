"""Neon-E2b: Controlled Live RL Training Ablation (H3 Valuation Slots, H5 Potential Shaping,
Pure Executed Trades, Non-Leaking PPO Self-Play, 4-Way H2H, & Verified Probe Control).

Disjoint seed blocks (zero overlap with Neon-E1 190k-223k or Neon-E2a 250k-322k):
  - Training env seeds:    arm-matched seed * 1000 + env_idx (seeds 101, 102, 103)
  - Pilot eval deals:      380_000 .. 380_199 (200 deals/table)
  - Confirmatory eval:     400_000 .. 400_999 (1000 CRN deals/seed/table = 3000 deals/arm)
  - Probe test deals:      410_000 .. 410_399 (400 disjoint deals)

Six controlled arms from identical BC init (checkpoints/bc_v2.pt, widened via pad_input):
  1. base_cc            : 85-d FlowFeaturizer, CardCounter slots + CardCounter phi_cc
  2. raw_exog           : 213-d RawExogFeaturizer (teval_quotes_trades h_t appended, CardCounter slots/phi_cc) [H3 control]
  3. slot_exog          : 85-d SlotExogFeaturizer (teval_quotes_trades 16 slots, CardCounter phi_cc)          [H3+H4]
  4. slot_exog_shaped   : 85-d SlotExogShapedFeaturizer (teval_quotes_trades 16 slots + aligned phi(p_t))     [H3+H4+H5]
  5. slot_trades_shaped : 85-d SlotExogShapedFeaturizer (PURE teval_trades_only 16 slots + aligned phi(p_t))  [Trades-only RL]
  6. slot_placebo       : 85-d SlotExogFeaturizer (placebo_trades_only hand-residual null)                    [Null control]
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from multiprocessing import Pool as MPPool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from figgie.actions import decode, legal_mask  # noqa: E402
from figgie.agents.registry import make as make_agent  # noqa: E402
from figgie.belief import channel_alpha_from_mi, sample_channel_cue  # noqa: E402
from figgie.engine import play  # noqa: E402
from figgie.rl.features import make_featurizer, obs_dim  # noqa: E402
from figgie.rl.neon_belief import (  # noqa: E402
    TABLES,
    BeliefPPOv2,
    CardCountProvider,
    FlowGRUProvider,
    load_ppo_cached,
)
from figgie.rl.policy import ActorCritic, PolicyAgent, load_net, save  # noqa: E402
from figgie.rl.train import Pool as PFSPPool, pad_input  # noqa: E402
from figgie.rl.vec import OppServer, VecEnv  # noqa: E402
from neon_e1_voi import _init_rsrun, boot_ci90  # noqa: E402

ARMS_ORDER = [
    "base_cc",
    "raw_exog",
    "slot_exog",
    "slot_exog_shaped",
    "slot_trades_shaped",
    "slot_placebo",
]


def arm_flow_spec(arm: str, enc_rel_dir: str) -> bool | str:
    """Return portable featurizer spec (relative to repo root so checkpoints reload anywhere)."""
    if arm == "base_cc":
        return True
    if arm == "raw_exog":
        return f"neon_raw_exog:{enc_rel_dir}/teval_quotes_trades.pt"
    if arm == "slot_exog":
        return f"neon_slot:{enc_rel_dir}/teval_quotes_trades.pt"
    if arm == "slot_exog_shaped":
        return f"neon_slot_shaped:{enc_rel_dir}/teval_quotes_trades.pt"
    if arm == "slot_trades_shaped":
        return f"neon_slot_shaped:{enc_rel_dir}/teval_trades_only.pt"
    if arm == "slot_placebo":
        return f"neon_slot:{enc_rel_dir}/placebo_trades_only.pt"
    raise ValueError(f"unknown arm: {arm}")


def save_full_checkpoint(
    path: Path,
    net: ActorCritic,
    opt: torch.optim.Optimizer,
    pool: PFSPPool,
    update: int,
    resumed_count: int,
) -> None:
    """Save FULL training state (model + optimizer + PFSP pool + EMA win rates + RNG states)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            config=net.config,
            state_dict={k: v.detach().cpu() for k, v in net.state_dict().items()},
            optimizer_state=opt.state_dict(),
            pool_members=pool.members,
            pool_next_id=pool.next_id,
            update=update,
            resumed_count=resumed_count,
            py_rng=random.getstate(),
            np_rng=np.random.get_state(),
            torch_rng=torch.get_rng_state(),
        ),
        f"{path}.tmp",
    )
    os.replace(f"{path}.tmp", path)         # a kill during the write must not lose the run


def train_arm_seed(
    arm: str,
    seed: int,
    flow_spec: bool | str,
    bc_init: str,
    run_dir: Path,
    *,
    updates: int = 500,
    envs: int = 32,
    steps: int = 512,
    chunk: int = 32,
    accum: int = 4,
    ppo_epochs: int = 4,
    lr: float = 2.5e-4,
    gamma: float = 0.995,
    lam: float = 0.95,
    clip: float = 0.2,
    ent_coef: float = 0.01,
    vf_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    beta: float = 0.5,
    lift_alpha: float = 0.1,
    p_sp: float = 0.3,
    warmup: int = 50,
    snap_every: int = 20,
    procs: int = 8,
    device: str = "cpu",
    resume: bool = True,
    rs_parent_dir: Path | None = None,
    kb_post: str = "tsinghua/figgie-neon/e2b-rl-shaping-and-selfplay",
    track: str = "tsinghua/figgie-neon/e2b-live-rl",
    predictions: list[str] | None = None,
    batched_opps: bool = False,
    rs_name: str | None = None,
    heur: str | None = None,
    on_update=None,         # T-7766: called as on_update(net, update, row) at update 0 and after every update
    fresh_on_resume: bool = False,  # T-7767: a resumed run draws new deals and action noise instead of replaying its first ones
    aux=None,               # T-7768: figgie.rl.world_model.AuxLoss, an extra loss on the unrolled policy state
    engine: str = "py", telemetry=None,     # T-7833: "c" steps the games in figgie/c_engine (figgie.c_env.CVecEnv)
) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    final_pt = run_dir / "final.pt"
    latest_pt = run_dir / "latest.pt"
    t_start = time.time()

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dev = torch.device(device)

    d_obs = obs_dim(flow_spec)
    net = load_net(bc_init)
    net = pad_input(net, d_obs)
    if isinstance(flow_spec, str):
        net.config["feat"] = flow_spec
    net = net.to(dev)
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=lr, eps=1e-5)
    pool = PFSPPool(p_sp=p_sp, net_config=net.config, heur=heur)

    first = 0
    resumed = False
    resumed_count = 0
    if resume and final_pt.exists():
        # Already completed on an earlier attempt before preemption
        meta_p = run_dir / "train_meta.json"
        if meta_p.exists():
            meta = json.loads(meta_p.read_text())
            meta["reused_completed"] = True
            return meta
    if resume and latest_pt.exists():
        ck = torch.load(latest_pt, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["state_dict"])
        net = net.to(dev)
        opt.load_state_dict(ck["optimizer_state"])
        for st in opt.state.values():
            for k, v in st.items():
                if isinstance(v, torch.Tensor):
                    st[k] = v.to(dev)
        pool.members = ck["pool_members"]
        pool.next_id = ck["pool_next_id"]
        first = int(ck["update"])
        resumed = True
        resumed_count = int(ck.get("resumed_count", 0)) + 1
        random.setstate(ck["py_rng"])
        np.random.set_state(ck["np_rng"])
        torch.set_rng_state(ck["torch_rng"])
        print(f"  [resume] {arm} s={seed} restored FULL state (opt+pool={len(pool.members)}+RNG) at upd={first}", flush=True)

    env_seed = seed
    if fresh_on_resume and resumed:
        env_seed = seed + 10_000 * resumed_count
        torch.cuda.manual_seed_all(env_seed)
        if dev.type == "cpu":
            torch.manual_seed(env_seed)

    rs = _init_rsrun(
        track,
        rs_name or f"e2b-{arm}-s{seed}",
        dict(arm=arm, seed=seed, flow=str(flow_spec), obs_dim=d_obs, hidden=net.config.get("hidden"), updates=updates, envs=envs, steps=steps,
             lr=lr, beta=beta, lift_alpha=lift_alpha, p_sp=p_sp, resumed=resumed, heur_pool=heur),
        rs_parent_dir / f"rsrun_{arm}_s{seed}",
        predictions=predictions or [],
        seed=seed,
        ticket=os.environ.get("COMPUTE_JOB"),
        tags={"rs.title": f"{rs_name or 'Neon-E2b PPO: ' + arm} (seed {seed})"},
        links={"post": kb_post},
    ) if rs_parent_dir is not None else None

    if engine == "c":
        from figgie.c_env import CVecEnv
        assert p_sp == 0.0 and heur and isinstance(flow_spec, bool), "the C backend has pool seats and flow obs only"
        venv = CVecEnv(envs, env_seed, (beta, gamma, lift_alpha, 0.1), heur=heur, device=device)
    else:
        venv = VecEnv(
            envs,
            procs,
            env_seed,
            dict(beta=beta, gamma=gamma, lift_alpha=lift_alpha, flow=flow_spec),
            dict(p_sp=p_sp, net_config=net.config, heur=heur),
            start="spawn",
            opp_server=OppServer(net.config, dev, seed=seed) if batched_opps else None,   # T-5894
        )
    B, T, D = envs, steps, d_obs
    Xc, Mc = venv.reset()
    h = net.init_state(B, dev)
    start = torch.ones(B, device=dev)
    logf = open(run_dir / "train_log.jsonl", "a")
    last_row = {}
    if on_update is not None and first == 0:
        on_update(net, 0, None)

    for upd in range(first + 1, updates + 1):
        t0 = time.time()
        Xs = torch.zeros(T, B, D, device=dev)
        Ms = torch.zeros(T, B, 257, dtype=torch.bool, device=dev)
        As = torch.zeros(T, B, dtype=torch.long, device=dev)
        LPs, Vs, Rs = (torch.zeros(T, B, device=dev) for _ in range(3))
        Ds = torch.zeros(T, B, device=dev)
        Zs = torch.zeros(T, B, net.hidden, device=dev) if aux is not None else None
        Hs = {}
        infos = []
        venv.sync(pool)
        net.eval()
        env_s = infer_s = 0.0
        with torch.no_grad():
            for t in range(T):
                X = torch.from_numpy(Xc).to(dev)
                M = torch.from_numpy(Mc).to(dev)
                h = h * (1 - start).unsqueeze(-1)
                Ds[t] = start
                if t % chunk == 0:
                    Hs[t] = h
                t_a = time.time()
                logits, v, h = net.step(X, h, M)
                if aux is not None:
                    Zs[t] = net.last_z
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
                Xs[t], Ms[t], As[t], LPs[t], Vs[t] = X, M, a, dist.log_prob(a), v
                act = a.cpu().numpy()                      # waits for the device
                t_b = time.time()
                Xc, Mc, R, Dn, new = venv.step(act)
                infer_s, env_s = infer_s + t_b - t_a, env_s + time.time() - t_b
                Rs[t] = torch.from_numpy(R).to(dev)
                start = torch.from_numpy(Dn.astype(np.float32)).to(dev)
                for info in new:
                    infos.append(info)
                    pool.record(info)
            Xl, Ml = torch.from_numpy(Xc).to(dev), torch.from_numpy(Mc).to(dev)
            _, v_last, _ = net.step(Xl, h * (1 - start).unsqueeze(-1), Ml)

        adv = torch.zeros(T, B, device=dev)
        last = torch.zeros(B, device=dev)
        for t in reversed(range(T)):
            nonterm = 1 - (Ds[t + 1] if t + 1 < T else start)
            nv = Vs[t + 1] if t + 1 < T else v_last
            delta = Rs[t] + gamma * nv * nonterm - Vs[t]
            last = delta + gamma * lam * nonterm * last
            adv[t] = last
        ret = adv + Vs

        if aux is not None:
            aux.prepare(net, upd, Xs, Zs, As, Rs, Ds)
        net.train()
        t_learn = time.time()
        ratio_max, norms = 0.0, []
        chunks = list(range(0, T, chunk))
        stats = dict(pg=0.0, vf=0.0, ent=0.0, kl=0.0, clipfrac=0.0, n=0)
        gnorms = []
        for _ in range(ppo_epochs):
            random.shuffle(chunks)
            for k, c0 in enumerate(chunks):
                sl = slice(c0, c0 + chunk)
                logits, v, _ = net.unroll(Xs[sl], Hs[c0], Ms[sl], Ds[sl])
                dist = torch.distributions.Categorical(logits=logits)
                lp = dist.log_prob(As[sl])
                ratio = (lp - LPs[sl]).exp()
                ad = adv[sl]
                ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                pg = -torch.min(ratio * ad, ratio.clamp(1 - clip, 1 + clip) * ad).mean()
                vf = 0.5 * (v - ret[sl]).pow(2).mean()
                ent = dist.entropy().mean()
                loss = pg + vf_coef * vf - ent_coef * ent
                if aux is not None:
                    ax, ax_stats = aux.loss(net, sl)
                    loss = loss + aux.coef * ax
                    for name, val in dict(wm=ax.item(), **ax_stats).items():
                        stats[name] = stats.get(name, 0.0) + val
                (loss / accum).backward()
                stats["pg"] += pg.item()
                stats["vf"] += vf.item()
                stats["ent"] += ent.item()
                stats["n"] += 1
                with torch.no_grad():
                    lr_ = lp - LPs[sl]
                    stats["kl"] += ((lr_.exp() - 1) - lr_).mean().item()
                    stats["clipfrac"] += ((ratio - 1).abs() > clip).float().mean().item()
                    if telemetry is not None:
                        ratio_max = max(ratio_max, ratio.max().item())
                if (k + 1) % accum == 0 or k == len(chunks) - 1:
                    # the world model's own weights are clipped apart, so the policy keeps its full clipping budget
                    gn = torch.nn.utils.clip_grad_norm_([p for name, p in net.named_parameters() if not name.startswith("wm.")], max_grad_norm)
                    if telemetry is not None:
                        norms.append(gn.item())
                    if aux is not None:
                        gnorms.append(gn.item())
                        torch.nn.utils.clip_grad_norm_(net.wm.parameters(), max_grad_norm)
                    opt.step()
                    opt.zero_grad()

        if upd > warmup and upd % snap_every == 0:
            pool.add(net)
        if upd == updates // 2 and not (run_dir / "snap_mid.pt").exists():   # T-5894: mid-run PFSP-era snapshot,
            torch.save(dict(config=net.config, state_dict={k: v.detach().cpu().clone() for k, v in  # rescoring
                                                           net.state_dict().items()}, update=upd, arm=arm, seed=seed),
                       run_dir / "snap_mid.pt")
        n = max(stats.pop("n"), 1)
        last_row = dict(
            update=upd,
            sec=round(time.time() - t0, 2),
            episodes=len(infos),
            profit=round(float(np.mean([i["profit"] for i in infos])), 3) if infos else None,
            win=round(float(np.mean([i["win"] for i in infos])), 4) if infos else None,
            lifts=round(float(np.mean([i["lifts"] for i in infos])), 3) if infos else None,
            pool=len(pool.members),
            reward=round(Rs.mean().item(), 5),
            **{k: round(v / n, 4) for k, v in stats.items()},
            ev=round(1.0 - (ret - Vs).var().item() / max(ret.var().item(), 1e-12), 4),    # critic explained variance
        )
        if aux is not None:
            last_row["gnorm"] = round(float(np.mean(gnorms)), 4)        # policy gradient norm before clipping, aux loss included
        if on_update is not None:
            on_update(net, upd, last_row)
        logf.write(json.dumps(last_row) + "\n")
        logf.flush()
        if rs is not None:
            m = {f"train/{k}": float(v) for k, v in last_row.items() if k not in ("update", "sec") and isinstance(v, (int, float))}
            if telemetry is not None:
                m.update(telemetry(net, upd, last_row, dict(
                    rows=B * T, tick=time.time() - t0, env_s=env_s, infer_s=infer_s, train_s=time.time() - t_learn,
                    ratio_max=ratio_max, grad_norm=float(np.mean(norms)), lr=lr, actions=As, infos=infos)))
            rs.log(m, step=upd)
        if upd % 50 == 0 or upd == updates:
            save_full_checkpoint(latest_pt, net, opt, pool, upd, resumed_count)
            print(f"  [{arm} s={seed}] upd {upd}/{updates} ({last_row['sec']}s) prof={last_row['profit']} win={last_row['win']} ent={last_row['ent']} kl={last_row['kl']}", flush=True)

    logf.close()
    venv.close()
    save(net.cpu(), str(final_pt), update=updates, arm=arm, seed=seed, resumed=resumed)
    meta = dict(
        arm=arm,
        seed=seed,
        updates=updates,
        resumed=resumed,
        resumed_count=resumed_count,
        seconds=round(time.time() - t_start, 1),
        final_pt=str(final_pt),
        last_train=last_row,
    )
    (run_dir / "train_meta.json").write_text(json.dumps(meta, indent=2))
    if rs is not None:
        rs.finish(summary={"final_update": updates, "train_profit": last_row.get("profit"), "resumed": int(resumed), "ckpt_path": str(final_pt)})
    del net, opt, pool
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return meta


# ---------------------------------------------------------------------------
# CRN Evaluation workers (T_eval, T_heldout, T_ppo_selfplay, 4-way H2H, Zero-shot ref)
# ---------------------------------------------------------------------------
_CKPT_CACHE: dict[str, ActorCritic] = {}


def _load_ckpt_cached(path: str) -> ActorCritic:
    if path not in _CKPT_CACHE:
        torch.set_num_threads(1)
        _CKPT_CACHE[path] = load_net(path)
    return _CKPT_CACHE[path]


def seat_table(table_kind: str, g: int) -> list[str]:
    """Pure: seat names for deal g. Fixed tables rotate one cyclic order, so each opponent always sits at the same
    offset from EGO. A "<table>_rs" kind (T-5894) keeps EGO at the same seat but shuffles the three opponents per deal
    with their own RNG, so the deals stay paired with the fixed-order table."""
    if table_kind == "T_ppo_selfplay":
        slots = ["EGO", "PPO_REF", "PPO_REF", "PPO_REF"]
    elif table_kind.endswith("_rs"):
        opps = list(TABLES[table_kind[:-3]])
        random.Random(g * 7919 + 13).shuffle(opps)
        slots = ["EGO"] + opps
    else:
        slots = ["EGO"] + TABLES[table_kind]
    rot = g % 4
    return slots[rot:] + slots[:rot]


def _eval_table_worker(job):
    ckpt_path, table_kind, ppo_ref_ckpt, deal_seeds = job
    torch.set_num_threads(1)
    net = _load_ckpt_cached(ckpt_path)
    uses_ref = table_kind == "T_ppo_selfplay" or "PPO_REF" in TABLES.get(table_kind.removesuffix("_rs"), [])
    ppo_ref = load_ppo_cached(ppo_ref_ckpt) if uses_ref else None
    out = []
    for g in deal_seeds:
        seated = seat_table(table_kind, g)
        ego_seat = seated.index("EGO")
        agents = []
        for i, n in enumerate(seated):
            if n == "EGO":
                agents.append(PolicyAgent(net, deterministic=True, seed=g * 10 + i))
            elif n == "PPO_REF":
                agents.append(PolicyAgent(ppo_ref, deterministic=False, seed=g * 10 + i))
            else:
                agents.append(make_agent(n, seed=g * 10 + i))
        res = play(agents, seed=1_000_000 + g)
        prof = float(res.profits[ego_seat])
        top = max(res.profits)
        nw = sum(p == top for p in res.profits)
        out.append((g, prof, float((prof == top) / nw), int(res.stats[ego_seat]["lifts"])))
    return out


def eval_ckpt_on_table(ckpt_path: str, table_kind: str, ppo_ref_ckpt: str, deals: list[int], workers: int) -> np.ndarray:
    chunks = [(ckpt_path, table_kind, ppo_ref_ckpt, deals[w::workers]) for w in range(workers)]
    with MPPool(workers) as pool:
        got = sorted((r for c in pool.map(_eval_table_worker, chunks) for r in c), key=lambda r: r[0])
    return np.array([r[1] for r in got], dtype=np.float64)


def _zeroshot_worker(job):
    enc_path, table_kind, ppo_ref_ckpt, deal_seeds = job
    torch.set_num_threads(1)
    ppo_net = load_ppo_cached(ppo_ref_ckpt)
    out = []
    for g in deal_seeds:
        rot = g % 4
        slots = ["EGO", "PPO_REF", "PPO_REF", "PPO_REF"] if table_kind == "T_ppo_selfplay" else ["EGO"] + TABLES[table_kind]
        seated = slots[rot:] + slots[:rot]
        ego_seat = seated.index("EGO")
        agents = []
        for i, n in enumerate(seated):
            if n == "EGO":
                prov = CardCountProvider() if enc_path is None else FlowGRUProvider(enc_path)
                agents.append(BeliefPPOv2(prov, ppo_net, deterministic=True))
            elif n == "PPO_REF":
                agents.append(PolicyAgent(ppo_net, deterministic=False, seed=g * 10 + i))
            else:
                agents.append(make_agent(n, seed=g * 10 + i))
        res = play(agents, seed=1_000_000 + g)
        out.append((g, float(res.profits[ego_seat])))
    return out


def eval_zeroshot_ref(enc_path: str | None, table_kind: str, ppo_ref_ckpt: str, deals: list[int], workers: int) -> np.ndarray:
    chunks = [(enc_path, table_kind, ppo_ref_ckpt, deals[w::workers]) for w in range(workers)]
    with MPPool(workers) as pool:
        got = sorted((r for c in pool.map(_zeroshot_worker, chunks) for r in c), key=lambda r: r[0])
    return np.array([r[1] for r in got], dtype=np.float64)


def _h2h_worker(job):
    arm_ckpts, deal_seeds = job  # list of 4 (arm_name, ckpt_path)
    torch.set_num_threads(1)
    nets = [(an, _load_ckpt_cached(cp)) for an, cp in arm_ckpts]
    out = []
    for g in deal_seeds:
        rot = g % 4
        seated = nets[rot:] + nets[:rot]
        agents = [PolicyAgent(net, deterministic=True, seed=g * 10 + i) for i, (_, net) in enumerate(seated)]
        res = play(agents, seed=1_000_000 + g)
        by_arm = {seated[i][0]: float(res.profits[i]) for i in range(4)}
        out.append((g, by_arm))
    return out


def eval_h2h(arm_ckpts: list[tuple[str, str]], deals: list[int], workers: int) -> dict[str, np.ndarray]:
    chunks = [(arm_ckpts, deals[w::workers]) for w in range(workers)]
    with MPPool(workers) as pool:
        got = sorted((r for c in pool.map(_h2h_worker, chunks) for r in c), key=lambda r: r[0])
    return {an: np.array([r[1][an] for r in got], dtype=np.float64) for an, _ in arm_ckpts}


# ---------------------------------------------------------------------------
# Known-Answer + Width-Matched Shuffled-Label Linear Probe Suite (Feynman #1/#4)
# ---------------------------------------------------------------------------
def _fit_ridge_softmax_mi(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray,
                          l2_grid: tuple[float, ...] = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)) -> float:
    """Inner-CV L2-regularized multinomial logistic probe returning held-out MI proxy (2 - CE_bits).
    Selecting L2 on an inner validation split prevents 128-d width-bias overfitting on shuffled labels."""
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    Xt_all = torch.from_numpy(((X_tr - mu) / sd).astype(np.float32))
    Xv = torch.from_numpy(((X_te - mu) / sd).astype(np.float32))
    Yt_all = torch.from_numpy(y_tr.astype(np.int64))
    Yv = torch.from_numpy(y_te.astype(np.int64))

    def _fit_eval(X_fit, Y_fit, X_ev, Y_ev, l2):
        torch.manual_seed(0)
        lin = torch.nn.Linear(X_fit.shape[1], 4)
        torch.nn.init.zeros_(lin.weight)
        torch.nn.init.zeros_(lin.bias)
        opt = torch.optim.LBFGS(lin.parameters(), lr=0.5, max_iter=60, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(lin(X_fit), Y_fit) + 0.5 * (l2 / len(X_fit)) * lin.weight.pow(2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            probs = torch.softmax(lin(X_ev), dim=-1).clamp(1e-6, 1.0)
            ce_bits = float(-torch.log2(probs[torch.arange(len(Y_ev)), Y_ev]).mean())
        return ce_bits

    # Inner 80/20 split of training data to pick L2 without touching X_te
    n_in = max(4, int(0.8 * len(Xt_all)))
    best_l2, best_ce = l2_grid[-1], float("inf")
    for l2 in l2_grid:
        ce = _fit_eval(Xt_all[:n_in], Yt_all[:n_in], Xt_all[n_in:], Yt_all[n_in:], l2)
        if ce < best_ce:
            best_ce, best_l2 = ce, l2
    ce_te = _fit_eval(Xt_all, Yt_all, Xv, Yv, best_l2)
    return round(2.0 - ce_te, 4)


def run_known_answer_probe_check(dim: int = 128, n_total: int = 1000, target_mi: float = 1.0) -> dict:
    """Verify probe recovers known 1.0-bit 4-SC signal in 128-d noise AND gives ~0.00b on shuffled labels."""
    rng = np.random.default_rng(777)
    y = rng.integers(0, 4, size=n_total)
    alpha = channel_alpha_from_mi(target_mi)
    X = rng.normal(0.0, 1.0, size=(n_total, dim)).astype(np.float32)
    cue_oh = np.zeros((n_total, 4), dtype=np.float32)
    for i in range(n_total):
        c = sample_channel_cue(int(y[i]), alpha, float(rng.random()), int(rng.integers(0, 3)))
        cue_oh[i, c] = 1.0
    X[:, :4] = cue_oh * 4.0  # embedded in 124 nuisance Gaussian dims
    n_tr = int(0.7 * n_total)
    mi_true = _fit_ridge_softmax_mi(X[:n_tr], y[:n_tr], X[n_tr:], y[n_tr:])
    y_shuf = rng.permutation(y)
    mi_null = _fit_ridge_softmax_mi(X[:n_tr], y_shuf[:n_tr], X[n_tr:], y_shuf[n_tr:])
    return dict(target_mi_bits=target_mi, recovered_mi_bits=mi_true, width_matched_null_mi_bits=mi_null, dim=dim)


def _record_hidden_worker(job):
    ckpt_path, deal_seeds, ticks = job
    torch.set_num_threads(1)
    net = _load_ckpt_cached(ckpt_path)
    flow = net.config.get("feat") or True
    Feat = make_featurizer(flow)
    out = []
    for g in deal_seeds:
        rot = g % 4
        slots = ["EGO"] + TABLES["T_eval"]
        seated = slots[rot:] + slots[:rot]
        ego_seat = seated.index("EGO")

        class _HiddenRec:
            name = "HiddenRec"

            def reset(self, obs):
                self.feat = Feat(obs)
                self.h = net.init_state(1)
                self.zs = {}

            @torch.no_grad()
            def act(self, obs):
                x = torch.from_numpy(self.feat(obs)).unsqueeze(0)
                m = torch.from_numpy(legal_mask(obs)).unsqueeze(0)
                logits, _, self.h = net.step(x, self.h, m)
                if obs.tick in ticks:
                    self.zs[obs.tick] = net.last_z[0].cpu().numpy().copy()
                return decode(int(logits.argmax(-1)))

        ego = _HiddenRec()
        agents = [ego if n == "EGO" else make_agent(n, seed=g * 10 + i) for i, n in enumerate(seated)]
        res = play(agents, seed=1_000_000 + g)
        out.append((g, int(res.game.goal), ego.zs))
    return out


def probe_checkpoint(ckpt_path: str, deals: list[int], workers: int, ticks: tuple[int, ...] = (120, 239)) -> dict:
    chunks = [(ckpt_path, deals[w::workers], ticks) for w in range(workers)]
    with MPPool(workers) as pool:
        got = sorted((r for c in pool.map(_record_hidden_worker, chunks) for r in c), key=lambda r: r[0])
    y = np.array([r[1] for r in got], dtype=np.int64)
    n_tr = int(0.7 * len(y))
    rng = np.random.default_rng(42)
    y_shuf = rng.permutation(y)
    out = {}
    for tk in ticks:
        Z = np.stack([r[2][tk] for r in got])
        mi = _fit_ridge_softmax_mi(Z[:n_tr], y[:n_tr], Z[n_tr:], y[n_tr:])
        mi_null = _fit_ridge_softmax_mi(Z[:n_tr], y_shuf[:n_tr], Z[n_tr:], y_shuf[n_tr:])
        out[str(tk)] = dict(
            probe_mi_bits=mi,
            width_matched_null_mi_bits=mi_null,
            net_mi_bits=round(mi - mi_null, 4),
            width=int(Z.shape[1]),
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="Fast exploratory pilot (60 upd, 1 seed, 200 eval deals)")
    ap.add_argument("--smoke", action="store_true", help="30-second smoke gate (2 upd, 1 seed, 4 eval deals)")
    ap.add_argument("--enc-rel-dir", default="encoders/neon_e2a", help="Relative dir containing frozen Neon-E2a encoders")
    ap.add_argument("--bc-init", default=str(ROOT / "checkpoints/bc_v2.pt"))
    ap.add_argument("--ppo-ref", default=str(ROOT / "checkpoints/ppo_v2.pt"))
    ap.add_argument("--seeds", default="101,102,103")
    ap.add_argument("--arms", default=",".join(ARMS_ORDER))
    ap.add_argument("--updates", type=int, default=500)
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--steps", type=int, default=512)
    ap.add_argument("--eval-games", type=int, default=1000)
    ap.add_argument("--probe-games", type=int, default=800)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    ap.add_argument("--kb-post", default="tsinghua/figgie-neon/e2b-rl-shaping-and-selfplay")
    ap.add_argument("--predictions", default="")
    a = ap.parse_args()

    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    if a.smoke:
        seeds = seeds[:1]
        a.updates = 2
        a.envs = 8
        a.steps = 64
        a.eval_games = 4
        a.probe_games = 40
        eval_start = 370_000
        probe_start = 375_000
        os.environ["COMPUTE_EXPLORATORY"] = "1"
    elif a.pilot:
        seeds = seeds[:1]
        a.updates = min(a.updates, 60)
        a.eval_games = min(a.eval_games, 200)
        a.probe_games = min(a.probe_games, 200)
        eval_start = 380_000
        probe_start = 385_000
        os.environ["COMPUTE_EXPLORATORY"] = "1"
    else:
        eval_start = 400_000
        probe_start = 410_000

    t0 = time.time()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    preds = [p for p in a.predictions.split(",") if p]
    track = "tsinghua/figgie-neon/e2b-live-rl"
    rs_main = _init_rsrun(
        track,
        "neon-e2b-smoke" if a.smoke else ("neon-e2b-pilot" if a.pilot else "neon-e2b-live-rl-ablation"),
        dict(pilot=a.pilot, smoke=a.smoke, arms=arms, seeds=seeds, updates=a.updates, eval_games=a.eval_games, enc_rel_dir=a.enc_rel_dir),
        out_dir / "rsrun_main",
        predictions=preds,
        seed=seeds[0],
        ticket=os.environ.get("COMPUTE_JOB"),
        tags={"rs.title": "Neon-E2b pilot: live RL H3+H4+H5 ablation" if (a.pilot or a.smoke) else "Neon-E2b confirmatory: live RL H3/H4/H5, pure trades, self-play & verified probe"},
        links={"post": a.kb_post},
    )

    # ------------------------------------------------------------------
    # PART 1: Train all arms x seeds from identical BC init (full resume!)
    # ------------------------------------------------------------------
    train_meta: dict[str, dict[str, dict]] = {}
    ckpts: dict[str, dict[int, str]] = {}
    for arm in arms:
        flow_spec = arm_flow_spec(arm, a.enc_rel_dir)
        train_meta[arm] = {}
        ckpts[arm] = {}
        for s in seeds:
            print(f"[E2b Train] arm={arm} seed={s} updates={a.updates} dev={dev} procs={a.procs}", flush=True)
            m = train_arm_seed(
                arm, s, flow_spec, a.bc_init, out_dir / "ckpts" / f"{arm}_s{s}",
                updates=a.updates, envs=a.envs, steps=a.steps, procs=a.procs, device=dev,
                resume=True,
                rs_parent_dir=None if (a.pilot or a.smoke) else out_dir / "runs",
                kb_post=a.kb_post, track=track, predictions=preds,
            )
            train_meta[arm][str(s)] = m
            ckpts[arm][s] = m["final_pt"]

    # ------------------------------------------------------------------
    # PART 2: CRN Evaluation on T_eval, T_heldout, T_ppo_selfplay
    # ------------------------------------------------------------------
    eval_tables = ["T_eval", "T_heldout", "T_ppo_selfplay"]
    eval_res: dict[str, dict] = {}
    for tbl in eval_tables:
        print(f"[E2b Eval] Suite {tbl} ({a.eval_games} CRN deals x {len(seeds)} seeds)...", flush=True)
        # Disjoint CRN deals per seed so total = len(seeds) * eval_games
        arm_vecs: dict[str, np.ndarray] = {}
        arm_by_seed: dict[str, dict[str, float]] = {}
        for arm in arms:
            per_s = []
            arm_by_seed[arm] = {}
            for si, s in enumerate(seeds):
                deals = list(range(eval_start + si * a.eval_games, eval_start + (si + 1) * a.eval_games))
                v = eval_ckpt_on_table(ckpts[arm][s], tbl, a.ppo_ref, deals, a.procs)
                per_s.append(v)
                arm_by_seed[arm][str(s)] = round(float(v.mean()), 3)
            arm_vecs[arm] = np.concatenate(per_s)

        # Zero-shot references on the exact same CRN deal set
        all_deals = list(range(eval_start, eval_start + len(seeds) * a.eval_games))
        zs = {
            "zeroshot_cc": eval_zeroshot_ref(None, tbl, a.ppo_ref, all_deals, a.procs),
            "zeroshot_quotes_trades": eval_zeroshot_ref(f"{a.enc_rel_dir}/teval_quotes_trades.pt", tbl, a.ppo_ref, all_deals, a.procs),
            "zeroshot_trades_only": eval_zeroshot_ref(f"{a.enc_rel_dir}/teval_trades_only.pt", tbl, a.ppo_ref, all_deals, a.procs),
        }

        base_v = arm_vecs["base_cc"]
        arms_summary = {}
        for arm in arms:
            v = arm_vecs[arm]
            d = v - base_v
            arms_summary[arm] = dict(
                profit=round(float(v.mean()), 3),
                profit_ci90=boot_ci90(v),
                gain_vs_base=round(float(d.mean()), 3),
                gain_vs_base_ci90=boot_ci90(d),
                by_seed=arm_by_seed[arm],
            )
        contrasts = {}
        pairs = [
            ("h3_slot_minus_raw", "slot_exog", "raw_exog"),
            ("h5_shaped_minus_unshaped", "slot_exog_shaped", "slot_exog"),
            ("slot_shaped_minus_base", "slot_exog_shaped", "base_cc"),
            ("trades_shaped_minus_base", "slot_trades_shaped", "base_cc"),
            ("slot_shaped_minus_trades", "slot_exog_shaped", "slot_trades_shaped"),
            ("placebo_minus_base", "slot_placebo", "base_cc"),
        ]
        for cname, a1, a2 in pairs:
            if a1 in arm_vecs and a2 in arm_vecs:
                diff = arm_vecs[a1] - arm_vecs[a2]
                contrasts[cname] = dict(value=round(float(diff.mean()), 3), ci90=boot_ci90(diff))
        zs_summary = {k: dict(profit=round(float(v.mean()), 3), profit_ci90=boot_ci90(v)) for k, v in zs.items()}
        eval_res[tbl] = dict(arms=arms_summary, contrasts=contrasts, zeroshot_ref=zs_summary)
        print("  " + " | ".join(f"{arm}={arms_summary[arm]['profit']:+.2f}" for arm in arms), flush=True)

    # ------------------------------------------------------------------
    # PART 3: 4-Way Competitive Head-to-Head RL Table
    # ------------------------------------------------------------------
    h2h_arms = [x for x in ["slot_exog_shaped", "slot_trades_shaped", "raw_exog", "base_cc"] if x in arms]
    h2h_summary = {}
    if len(h2h_arms) == 4:
        print(f"[E2b H2H] 4-way simultaneous table {h2h_arms} ({a.eval_games} deals x {len(seeds)} seeds)...", flush=True)
        agg = {an: [] for an in h2h_arms}
        for si, s in enumerate(seeds):
            deals = list(range(eval_start + si * a.eval_games, eval_start + (si + 1) * a.eval_games))
            res_s = eval_h2h([(an, ckpts[an][s]) for an in h2h_arms], deals, a.procs)
            for an in h2h_arms:
                agg[an].append(res_s[an])
        for an in h2h_arms:
            v = np.concatenate(agg[an])
            h2h_summary[an] = dict(profit=round(float(v.mean()), 3), profit_ci90=boot_ci90(v))
        print("  H2H: " + " | ".join(f"{an}={h2h_summary[an]['profit']:+.2f}" for an in h2h_arms), flush=True)

    # ------------------------------------------------------------------
    # PART 4: Verified Probe Suite (Known-Answer + Width-Matched Shuffled Null)
    # ------------------------------------------------------------------
    print(f"[E2b Probe] Known-answer 1.0-bit check + width-matched shuffled-label null ({a.probe_games} deals)...", flush=True)
    ka = run_known_answer_probe_check(dim=128, n_total=200 if a.smoke else max(1000, a.probe_games), target_mi=1.0)
    probe_deals = list(range(probe_start, probe_start + a.probe_games))
    arm_probes = {}
    for arm in arms:
        arm_probes[arm] = probe_checkpoint(ckpts[arm][seeds[0]], probe_deals, a.procs)
    max_arm_null = round(max(arm_probes[arm][tk]["width_matched_null_mi_bits"] for arm in arms for tk in ("120", "239")), 4)
    probe_ka_ok = bool(0.80 <= ka["recovered_mi_bits"] <= 1.20 and abs(ka["width_matched_null_mi_bits"]) <= 0.06)
    probe_null_ok = bool(max_arm_null <= 0.08)
    print(f"  Known-answer: rec={ka['recovered_mi_bits']}b null={ka['width_matched_null_mi_bits']}b | max_arm_null={max_arm_null}b", flush=True)

    from provenance import flag_exploratory, provenance

    prov = provenance(script="scripts/neon_e2b_train_eval.py")
    evaluator_stamp = f"neon_e2b_train_eval@{prov['code_commit'][:12]}"

    def _c(tbl, key):
        return eval_res[tbl]["contrasts"].get(key, {}).get("value", 0.0)

    def _p(tbl, arm):
        return eval_res[tbl]["arms"].get(arm, {}).get("profit", 0.0)

    bindings = dict(
        evaluator=evaluator_stamp,
        # T_eval absolute profits & decisive contrasts
        teval_base_cc=_p("T_eval", "base_cc"),
        teval_raw_exog=_p("T_eval", "raw_exog"),
        teval_slot_exog=_p("T_eval", "slot_exog"),
        teval_slot_exog_shaped=_p("T_eval", "slot_exog_shaped"),
        teval_slot_trades_shaped=_p("T_eval", "slot_trades_shaped"),
        teval_slot_placebo=_p("T_eval", "slot_placebo"),
        teval_h3_slot_minus_raw=_c("T_eval", "h3_slot_minus_raw"),
        teval_h5_shaped_minus_unshaped=_c("T_eval", "h5_shaped_minus_unshaped"),
        teval_slot_shaped_minus_base=_c("T_eval", "slot_shaped_minus_base"),
        teval_trades_shaped_minus_base=_c("T_eval", "trades_shaped_minus_base"),
        teval_placebo_minus_base=_c("T_eval", "placebo_minus_base"),
        # Held-out table generalization
        theldout_slot_shaped_minus_base=_c("T_heldout", "slot_shaped_minus_base"),
        theldout_trades_shaped_minus_base=_c("T_heldout", "trades_shaped_minus_base"),
        # Non-leaking PPO self-play table (Feynman catch)
        selfplay_slot_shaped_minus_base=_c("T_ppo_selfplay", "slot_shaped_minus_base"),
        selfplay_trades_shaped_minus_base=_c("T_ppo_selfplay", "trades_shaped_minus_base"),
        selfplay_h3_slot_minus_raw=_c("T_ppo_selfplay", "h3_slot_minus_raw"),
        # 4-way competitive H2H
        h2h_slot_shaped_profit=h2h_summary.get("slot_exog_shaped", {}).get("profit", 0.0),
        h2h_trades_shaped_profit=h2h_summary.get("slot_trades_shaped", {}).get("profit", 0.0),
        h2h_raw_exog_profit=h2h_summary.get("raw_exog", {}).get("profit", 0.0),
        h2h_base_cc_profit=h2h_summary.get("base_cc", {}).get("profit", 0.0),
        # Verified probe validity
        probe_known_answer_mi=ka["recovered_mi_bits"],
        probe_known_answer_null_mi=ka["width_matched_null_mi_bits"],
        probe_max_arm_null_mi=max_arm_null,
    )

    summary = dict(
        evaluator=evaluator_stamp,
        pilot=bool(a.pilot or a.smoke),
        seconds=round(time.time() - t0, 1),
        gates=dict(
            probe_known_answer_ok=probe_ka_ok,
            probe_null_ok=probe_null_ok,
            valid=bool(probe_ka_ok and probe_null_ok),
        ),
        bindings=bindings,
        train_meta=train_meta,
        eval=eval_res,
        h2h=h2h_summary,
        probes=dict(known_answer=ka, arms=arm_probes),
        _provenance=prov,
    )
    summary = flag_exploratory(summary, always=bool(a.pilot or a.smoke))
    sp = out_dir / "summary.json"
    sp.write_text(json.dumps(summary, indent=2))
    (out_dir / "DONE").write_text(f"{evaluator_stamp}\n")
    if rs_main is not None:
        rs_main.artifact(sp)
        rs_main.finish(summary={k: v for k, v in bindings.items() if isinstance(v, (int, float))})
    print(f"[Neon-E2b] Done in {summary['seconds']}s -> {sp}", flush=True)


if __name__ == "__main__":
    main()
