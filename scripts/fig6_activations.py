"""Data for the final paper's activation figure (fig6_activations_inferno): forward passes only, no training of nets.

The E0 recorder (none_s0) plays probe-table games with indices [0, --games), game seeds 50_000 + i, the same table as
scripts/common_probe.record_chunk. Those games are disjoint from the supervised encoder's training games [10000, 20000).
At every decision the recorder also logs the CardCounter goal posterior from its own seat (figgie.belief.goal_posterior
of the CS224R lower-bound counts). Three networks then read exactly the recorded inputs from a fresh state:

  random   ActorCritic with gru_s0's config, torch.manual_seed(0), untrained
  ppo      runs/memory/gru_s0/final.pt (PPO GRU, hidden 128)
  sup      the frozen supervised sequence GRU encoder (hidden 128, the H1 recipe of #5119 widened to 128, trained by
           scripts/train_encoder.py on games [10000, 20000)); its own head gives a goal posterior at every tick

For each network and tick, the controlled_probe_v2 probe (standardise + LogisticRegressionCV, 5-fold out-of-fold
probabilities) reads the goal suit from the core output at that tick. Unit order: the per-unit weight for the shown
deal's goal suit of a probe fit on the last-tick state of the other games.

The shown deal is chosen by a fixed rule (illustrative, not typical): the supervised head's goal probability is
< 0.4 at tick 40 and > 0.8 at tick 239 and the first tick after which it stays > 0.5 is closest to tick 120.

    python scripts/fig6_activations.py --record nets/none_s0.pt --ppo nets/gru_s0.pt --enc enc/encoder.pt \
        --games 300 --workers 6 --out out/fig6.npz
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from controlled_probe_v2 import probe  # noqa: E402
from probe_ppo import OPPONENTS  # noqa: E402


def record_chunk(job):
    import torch
    torch.set_num_threads(1)
    from figgie.agents.cs224r import CardCounter
    from figgie.agents.registry import make
    from figgie.belief import goal_posterior
    from figgie.engine import play
    from figgie.rl.policy import PolicyAgent, load_net

    class Recorder(PolicyAgent):
        def reset(self, obs):
            super().reset(obs)
            self.xs, self.ticks, self.cc_post, f = [], [], [], self.feat
            cc = CardCounter(obs)

            def featurize(o):
                x = f(o)
                self.xs.append(x)
                self.ticks.append(o.tick)
                self.cc_post.append(goal_posterior(cc.update(o)))
                return x
            self.feat = featurize

    ckpt, idx = job
    net = load_net(ckpt)
    out = []
    for i in idx:
        agent = Recorder(net, deterministic=True)
        opps = [make(n, seed=1000 + i * 7 + k + 1) for k, n in enumerate(OPPONENTS)]
        res = play([agent] + opps, seed=50_000 + i)
        tr = np.array([(t.tick, t.suit, t.price, t.buyer, t.seller, int(t.buyer_aggressed)) for t in res.game.trades],
                      dtype=np.int32).reshape(-1, 6)
        out.append((i, res.game.goal, np.stack(agent.xs).astype(np.float32), np.array(agent.ticks),
                    np.array(agent.cc_post, dtype=np.float32), tr))
    return out


def unroll(net, X):
    """X [G, T, D] -> core output at every tick [G, T, H]."""
    import torch
    with torch.no_grad():
        x = torch.from_numpy(X).transpose(0, 1)
        e = net.enc(x)
        z = net._gru_unroll(e, net.init_state(x.shape[1]), torch.zeros(x.shape[0], x.shape[1]))
    return z.transpose(0, 1).numpy()


def probe_job(job):
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    name, t, Z, y = job
    return name, t, probe(Z, y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", required=True)
    ap.add_argument("--ppo", required=True)
    ap.add_argument("--enc", required=True)
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--tick-step", type=int, default=1)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.workers)
    from figgie.rl.policy import ActorCritic, load_net

    chunks = [(a.record, list(range(w, a.games, a.workers))) for w in range(a.workers)]
    with Pool(a.workers) as pool:
        games = sorted((g for c in pool.map(record_chunk, chunks) for g in c), key=lambda g: g[0])
    assert [g[0] for g in games] == list(range(a.games))
    assert len({len(g[2]) for g in games}) == 1
    X = np.stack([g[2] for g in games])
    y = np.array([g[1] for g in games])
    ticks = games[0][3]
    assert all((g[3] == ticks).all() for g in games)
    cc = np.stack([g[4] for g in games])                             # [G, T, 4]
    G, T, _ = X.shape

    ppo = load_net(a.ppo)
    assert ppo.arch == "gru", ppo.arch
    torch.manual_seed(0)
    rnd = ActorCritic(**ppo.config).eval()
    e = torch.load(a.enc, map_location="cpu", weights_only=True)
    gru = torch.nn.GRU(e["in_dim"], e["hidden"], batch_first=True)
    gru.load_state_dict(e["gru"])
    head = torch.nn.Linear(e["hidden"], 4)
    head.load_state_dict(e["head"])
    assert e["in_dim"] == X.shape[-1], (e["in_dim"], X.shape)
    with torch.no_grad():
        Xn = (torch.from_numpy(X) - e["mu"]) / e["sd"]
        zs, _ = gru(Xn)
        sup_head = torch.softmax(head(zs), -1).numpy()               # [G, T, 4]
    Z = dict(random=unroll(rnd, X), ppo=unroll(ppo, X), sup=zs.numpy())

    # Shown deal, by the fixed rule in the docstring.
    pg = sup_head[np.arange(G), :, y]                                # [G, T]
    t40, tend = min(40, T - 1), T - 1
    cand = []
    for i in range(G):
        if pg[i, t40] < 0.4 and pg[i, tend] > 0.8:
            above = pg[i] > 0.5
            first = next(t for t in range(T) if above[t:].all())
            cand.append((abs(first - 120), i, first))
    rule = "sup p(goal) < 0.4 at tick 40, > 0.8 at tick 239, stays > 0.5 from tick nearest 120"
    if not cand:                                                     # smoke runs with few games
        i = int(np.argmax(pg[:, tend] - pg[:, t40]))
        cand, rule = [(0, i, -1)], "fallback: largest rise of sup p(goal) from tick 40 to 239"
    cand.sort()
    _, deal, cross = cand[0]

    # Per-tick probes, out of fold.
    tsel = sorted(set(range(0, T, a.tick_step)) | {T - 1})
    jobs = [(n, t, Z[n][:, t], y) for n in Z for t in tsel] + [("input", t, X[:, t], y) for t in tsel]
    with Pool(a.workers) as pool:
        res = pool.map(probe_job, jobs, chunksize=4)
    P = {n: np.full((len(tsel), G, 4), np.nan, np.float32) for n in list(Z) + ["input"]}
    for n, t, p in res:
        P[n][tsel.index(t)] = p

    # Unit order: per-unit goal-suit weight of the last-tick probe fit on the other games (standardised states).
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    keep = np.arange(G) != deal
    W, MU, SD = {}, {}, {}
    for n in Z:
        sc = StandardScaler().fit(Z[n][keep, -1])
        clf = LogisticRegressionCV(Cs=[1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0], max_iter=3000,
                                   cv=StratifiedKFold(5, shuffle=True, random_state=1)).fit(sc.transform(Z[n][keep, -1]),
                                                                                             y[keep])
        W[n], MU[n], SD[n] = clf.coef_.astype(np.float32), sc.mean_.astype(np.float32), sc.scale_.astype(np.float32)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a.out, y=y, ticks=ticks, tsel=np.array(tsel), deal=deal, cc=cc.astype(np.float32), sup_head=sup_head,
        trades=games[deal][5], **{f"z_{n}": Z[n][deal] for n in Z}, **{f"p_{n}": P[n] for n in P},
        **{f"w_{n}": W[n] for n in W}, **{f"mu_{n}": MU[n] for n in MU}, **{f"sd_{n}": SD[n] for n in SD})
    acc = {n: [float((P[n][k].argmax(1) == y).mean()) for k in range(len(tsel))] for n in P}
    info = dict(games=[0, G], seeds=[50_000, 50_000 + G], record=a.record, ppo=a.ppo, enc=a.enc, deal=int(deal),
                deal_seed=50_000 + int(deal), goal=int(y[deal]), cross_tick=int(cross), rule=rule,
                n_candidates=len(cand), acc_last={n: round(100 * v[-1], 2) for n, v in acc.items()},
                sup_head_acc_last=round(100 * float((sup_head[:, -1].argmax(1) == y).mean()), 2),
                cc_acc_last=round(100 * float((cc[:, -1].argmax(1) == y).mean()), 2), T=int(T))
    Path(a.out).with_suffix(".json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
