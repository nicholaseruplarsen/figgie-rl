"""Analysis 4: single-deal attribution trace (Stockfish `eval` trace style) on a sealed T_clean_rs deal.

Deal choice (deterministic, from sealed and ablation per-deal profits): among seed 301 and 307 confirm deals,
rank by min(m2 - slot_pool, m2 - m2[mean_hyp_w]) so the deal is one M2 wins outright and loses when only the
belief-dependence of hyp_w is cut; take the top one whose pivotal action is a trade.

The deal is replayed with the sealed seating (wb_core._worker); per tick we log the goal suit, M2's encoder
posterior P(goal), hand, cash and action, and the decomposed logits of the chosen action and of the action M2 would
take with hyp_w at b_bar (same z, single step): actor(z), hyp_c(b), hyp_w by slot group, and the fitted symbolic
head's contribution by family. slot_pool and oracle replay the same deal for their own trajectories.

  python scripts/whitebox/trace.py            -> results/t5894/whitebox/trace.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wb_core as W  # noqa: E402
import ablate as A  # noqa: E402


def pick_deal(seeds=(301, 307)):
    rows = []
    for s in seeds:
        m2 = A.load(512, s, "T_clean_rs", "intact")
        sp = A.load(512, s, "T_clean_rs", "slot_pool")
        mh = A.load(512, s, "T_clean_rs", "mean_hyp_w")
        for i, g in enumerate(W.eval_deals(s, len(mh))):
            rows.append((min(m2[i] - sp[i], m2[i] - mh[i]), s, g, m2[i], sp[i], mh[i]))
    rows.sort(reverse=True)
    return rows[:20]


def play_deal(arm, seed, g, spec="intact", aux=None, record=False, graft=None):
    from figgie.actions import decode, legal_mask
    from figgie.agents.registry import make as make_agent
    from figgie.engine import SUITS, play
    from figgie.rl.features import make_featurizer
    from figgie.rl.neon_belief import load_ppo_cached
    from figgie.rl.policy import PolicyAgent
    from neon_e2b_train_eval import seat_table
    net = W.build_net(arm, 512, seed, spec, aux)
    ref = load_ppo_cached(W.PPO_REF)
    log = []

    class Rec(PolicyAgent):
        @torch.no_grad()
        def act(self, obs):
            x = torch.from_numpy(self.feat(obs)).unsqueeze(0)
            m = torch.from_numpy(legal_mask(obs)).unsqueeze(0)
            logits, v, self.h = self.net.step(x, self.h, m)
            a = int(logits.argmax(-1))
            row = dict(t=obs.tick, hand=list(obs.hand), cash=obs.cash, a=a, value=float(v))
            if record and self.net.hyper:
                z = self.net.last_z
                d = W.decompose(self.net, z, x)
                u = self.net.hyp_w(z).unflatten(-1, (16, -1))[0]
                b = x[0, W.M2_IDX]
                bb = torch.as_tensor(aux_b, dtype=torch.float32)
                base = d["actor"][0] + d["hyp_c"][0] + (bb[:, None] * u).sum(0)
                alt = int(base.masked_fill(~m[0], -1e9).argmax())
                dev = (b - bb)[:, None] * u
                sym = None
                if graft is not None:
                    th = torch.as_tensor(graft["theta"])
                    fams = graft["families"]
                    # contribution of each family block of the symbolic head
                    sym = {}
                    lo = 0
                    for name in ["plain"] + list(fams):
                        n = W.sym_features(x, () if name == "plain" else (name,)).shape[-1] - (0 if name == "plain" else 86)
                        blk = W.sym_features(x, () if name == "plain" else (name,))[0, (0 if name == "plain" else 86):]
                        sym[name] = (blk @ th[lo:lo + n]).numpy()
                        lo += n

                def parts(ai):
                    out = dict(actor=float(d["actor"][0, ai]), hyp_c=float(d["hyp_c"][0, ai]),
                               hyp_w_mean_b=float((bb[:, None] * u)[:, ai].sum()),
                               hyp_w_dev={gname: float(dev[ix, ai].sum()) for gname, ix in W.SLOT_GROUPS.items()},
                               total=float(logits[0, ai]))
                    if sym is not None:
                        out["sym"] = {k: float(v_[ai]) for k, v_ in sym.items()}
                    return out
                row.update(p_goal=[float(v_) for v_ in x[0, 45:49]], alt=alt, chosen=parts(a), alt_parts=parts(alt),
                           margin=float(logits[0, a] - logits[0, alt]))
            log.append(row)
            return decode(a)

    aux_b = aux["b_bar"] if aux is not None else None
    seated = seat_table("T_clean_rs", g)
    ego = seated.index("EGO")
    agents = []
    for i, n in enumerate(seated):
        if n == "EGO":
            agents.append(Rec(net, deterministic=True, seed=g * 10 + i))
        elif n == "PPO_REF":
            agents.append(PolicyAgent(ref, deterministic=False, seed=g * 10 + i))
        else:
            agents.append(make_agent(n, seed=g * 10 + i))
    res = play(agents, seed=1_000_000 + g)
    trades = [dict(t=tr.tick, suit=SUITS[tr.suit], price=tr.price, ego_buy=tr.buyer == ego, ego_sell=tr.seller == ego)
              for tr in res.game.trades if ego in (tr.buyer, tr.seller)]
    return dict(profit=float(res.profits[ego]), goal=int(res.game.goal), goal_name=SUITS[res.game.goal],
                sizes=list(res.game.sizes), final_hand=list(res.game.hands[ego]), seats=seated, ego=ego,
                hands_final=[list(h) for h in res.game.hands], ticks=log, ego_trades=trades)


def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    os.chdir(W.ROOT)
    cands = pick_deal()
    out = {"candidates": [dict(score=float(c[0]), seed=c[1], deal=c[2], m2=float(c[3]), slot_pool=float(c[4]),
                               mean_hyp_w=float(c[5])) for c in cands]}
    for c in cands:
        seed, g = c[1], c[2]
        aux = torch.load(W.OUT / f"ablation_aux_h512_s{seed}.pt", weights_only=False)
        graft = torch.load(W.OUT / "grafts" / f"graft_sym_h512_s{seed}.pt", weights_only=False)["graft"]
        m2 = play_deal("m2_pool", seed, g, aux=aux, record=True, graft=graft)
        assert m2["profit"] == c[3], (m2["profit"], c[3])
        if any(t["ego_buy"] or t["ego_sell"] for t in m2["ego_trades"]):
            break
    out["deal"] = dict(seed=seed, deal=g)
    out["m2"] = m2
    out["slot_pool"] = play_deal("slot_pool", seed, g)
    out["mean_hyp_w"] = play_deal("m2_pool", seed, g, "mean_hyp_w", aux)
    out["oracle"] = play_deal("oracle", seed, g)
    for k in ("slot_pool", "oracle"):
        assert out[k]["profit"] == A.load(512, seed, "T_clean_rs", k)[g - W.eval_deals(seed, 1)[0]]
    (W.OUT / "trace.json").write_text(json.dumps(out))
    print(json.dumps({k: out[k]["profit"] for k in ("m2", "slot_pool", "mean_hyp_w", "oracle")}), seed, g,
          out["m2"]["goal_name"], out["m2"]["ego_trades"][:12])


if __name__ == "__main__":
    main()
