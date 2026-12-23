"""T-7766: the frozen-base residual head and its featurizers, diagnostics and scorer."""
import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import t7766_core as C  # noqa: E402
from figgie.rl.neon_e2b_feats import PERMS, placebo_perm, SLOT_IDX, temper_to_prior  # noqa: E402
from figgie.rl.policy import ActorCritic, FrozenSlotsGatedHypernet, entropy_gate, load_net, save  # noqa: E402

A, EXTRA = 257, list(range(85, 101))


def make(gate="entropy", head_idx=SLOT_IDX, obs_dim=85, seed=0):
    torch.manual_seed(seed)
    base = ActorCritic(obs_dim=85, hidden=32, feat="neon_slot:x.pt").eval()
    torch.nn.init.normal_(base.actor.weight)
    return base, FrozenSlotsGatedHypernet.from_base(base, head_idx, gate, obs_dim=obs_dim).eval()


def batch(T=5, B=4, D=85, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, B, D, generator=g)
    x[..., 45:49] = torch.softmax(2 * torch.randn(T, B, 4, generator=g), -1)
    mask = torch.rand(T, B, A, generator=g) > 0.3
    mask[..., 0] = True
    done = torch.zeros(T, B)
    done[2, 1] = 1
    return x, mask, done


def scramble(net, seed=3):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in net.head_parameters():
            p.normal_(0, 0.3, generator=g)


@pytest.mark.parametrize("gate", ["entropy", "none"])
def test_init_is_exactly_the_base(gate):
    base, net = make(gate)
    x, m, d = batch()
    s = torch.randn(4, 32)
    for f in ("step", "unroll"):
        args = (x[0], s, m[0]) if f == "step" else (x, s, m, d)
        a, b = getattr(base, f)(*args), getattr(net, f)(*args)
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_only_the_head_gets_gradients_and_moves():
    base, net = make()
    x, m, d = batch()
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(3):
        logits, v, _ = net.unroll(x, torch.zeros(4, 32), m, d)
        (torch.log_softmax(logits, -1)[..., 0].mean() + v.pow(2).mean()).backward()
        for n, p in net.named_parameters():
            if n.startswith("res_"):
                assert p.grad is not None and p.grad.abs().sum() > 0, n
            else:
                assert not p.requires_grad and p.grad is None, n
        opt.step()
        opt.zero_grad()
    for n, p in base.named_parameters():
        assert torch.equal(p, dict(net.named_parameters())[n]), n


def test_uniform_belief_recovers_the_base_logits_exactly():
    base, net = make()
    scramble(net)
    x, m, d = batch()
    x[..., 45:49] = 0.25
    want, got = base.unroll(x, torch.zeros(4, 32), m, d)[0], net.unroll(x, torch.zeros(4, 32), m, d)[0]
    assert torch.equal(want, got)
    ungated = make("none")[1]
    ungated.load_state_dict(net.state_dict())
    assert not torch.allclose(want, ungated.unroll(x, torch.zeros(4, 32), m, d)[0])


def test_gate_shrinks_the_residual_continuously():
    base, net = make()
    scramble(net)
    x, m, d = batch()
    m[:] = True
    gaps = []
    for w in (1.0, 0.3, 0.1, 0.01):
        y = x.clone()
        y[..., 45:49] = 0.25 + w * (x[..., 45:49] - 0.25)
        gaps.append((net.unroll(y, torch.zeros(4, 32), m, d)[0] - base.unroll(y, torch.zeros(4, 32), m, d)[0]).abs().max())
    assert gaps == sorted(gaps, reverse=True) and gaps[-1] < 1e-2


def test_entropy_gate_range():
    p = torch.tensor([[1.0, 0, 0, 0], [0.25] * 4, [0.5, 0.5, 0, 0]])
    g = entropy_gate(p)
    assert g[1] == 0 and g[0] == pytest.approx(1, abs=1e-5) and g[2] == pytest.approx(0.5, abs=1e-5)


def test_extra_belief_reaches_only_the_head():
    base, net = make(head_idx=EXTRA, obs_dim=101)
    scramble(net)
    x, m, d = batch(D=101)
    y = x.clone()
    y[..., 85:] += 1
    a, b = net.unroll(x, torch.zeros(4, 32), m, d), net.unroll(y, torch.zeros(4, 32), m, d)
    assert not torch.equal(a[0], b[0])
    x[..., 45:49] = y[..., 45:49] = 0.25
    assert torch.equal(net.unroll(x, torch.zeros(4, 32), m, d)[0], base.unroll(y[..., :85], torch.zeros(4, 32), m, d)[0])


def test_step_matches_unroll():
    _, net = make()
    scramble(net)
    x, m, _ = batch()
    s, out = torch.zeros(4, 32), []
    for t in range(len(x)):
        lg, v, s = net.step(x[t], s, m[t])
        out.append((lg, v))
    lg, v, _ = net.unroll(x, torch.zeros(4, 32), m, torch.zeros(5, 4))
    assert torch.allclose(lg, torch.stack([o[0] for o in out]), atol=1e-4)
    assert torch.allclose(v, torch.stack([o[1] for o in out]), atol=1e-4)


def test_checkpoint_round_trip(tmp_path):
    _, net = make(head_idx=EXTRA, obs_dim=101)
    scramble(net)
    save(net, tmp_path / "n.pt")
    back = load_net(tmp_path / "n.pt")
    assert isinstance(back, FrozenSlotsGatedHypernet) and back.config == net.config
    assert sum(p.numel() for p in back.parameters() if p.requires_grad) == sum(p.numel() for p in net.head_parameters())
    x, m, d = batch(D=101)
    assert torch.equal(back.unroll(x, torch.zeros(4, 32), m, d)[0], net.unroll(x, torch.zeros(4, 32), m, d)[0])
    base = ActorCritic(obs_dim=85, hidden=32)
    save(base, tmp_path / "b.pt")
    assert type(load_net(tmp_path / "b.pt")) is ActorCritic


# ---------------------------------------------------------------- tempering and the placebo
def test_tempering_limits():
    prior = (0.4, 0.3, 0.2, 0.1)
    assert temper_to_prior((0.25,) * 4, prior) == pytest.approx(prior)          # no confidence: the hand prior, not 1/4
    assert temper_to_prior((1.0, 0, 0, 0), prior) == pytest.approx((1, 0, 0, 0), abs=1e-6)
    assert temper_to_prior(prior, prior) == pytest.approx(prior)
    rng = random.Random(0)
    for _ in range(50):
        p, q = (np.array([rng.random() + 1e-3 for _ in range(4)]) for _ in range(2))
        p, q = p / p.sum(), q / q.sum()
        t = np.array(temper_to_prior(p, q))
        u = -(p * np.log(p)).sum() / math.log(4)
        # the order-flow log-likelihood ratio is scaled by 1/T, the prior log odds are not
        lr = lambda v: np.log(v / v[0]) - np.log(q / q[0])      # noqa: E731
        assert lr(t) == pytest.approx((1 - u * u) * lr(p), abs=1e-9)


@pytest.fixture(scope="module")
def encoder(tmp_path_factory):
    torch.manual_seed(0)
    gru, head = torch.nn.GRU(85, 8), torch.nn.Linear(8, 4)
    p = tmp_path_factory.mktemp("enc") / "enc.pt"
    torch.save(dict(gru=gru.state_dict(), head=head.state_dict(), mu=torch.zeros(85), sd=torch.ones(85), in_dim=85, hidden=8,
                    every_tick=True, mask_kind="opponly", opp_only=True, residual=True, residual_base="hand"), p)
    return str(p)


def games(kind, enc, n):
    """Featurize the first decision of n fresh deals (no policy, no play)."""
    from figgie.engine import Config, Game, Obs
    from figgie.rl.features import make_featurizer, obs_dim
    for g in range(n):
        game = Game(Config(), g)
        o = Obs(game, g % 4)
        f = make_featurizer(f"{kind}:{enc}")(o)
        x = f(o)
        assert x.shape == (obs_dim(f"{kind}:{enc}"),)
        yield game, f, x


@pytest.mark.parametrize("kind", ["neon_slot_temper", "neon_slot_shufbelief"])
def test_base_inputs_are_untouched(kind, encoder):
    for (_, _, x), (_, _, y) in zip(games(kind, encoder, 20), games("neon_slot", encoder, 20)):
        assert np.array_equal(x[:85], y)


def test_placebo_permutes_suits_keeps_entropy_and_is_goal_blind(encoder):
    hits, seen = [], set()
    for game, f, x in games("neon_slot_shufbelief", encoder, 3000):
        assert x[85:89] == pytest.approx(x[45:49][list(f.perm)])
        seen.add(f.perm)
        hits.append(x[85 + int(game.goal)])
    assert seen == set(PERMS)
    assert abs(np.mean(hits) - 0.25) < 4 * np.std(hits) / math.sqrt(len(hits))


def test_placebo_draw_is_uniform_over_deals_and_hidden_from_the_policy():
    from collections import Counter, defaultdict
    from figgie.engine import Game
    n, own, keys, by_hand = 40_000, 0, Counter(), defaultdict(set)
    for g in range(n):
        game, me = Game(None, 5_000_000 + g), g % 4
        perm = placebo_perm(game.hands0, me)
        own += perm[game.goal] == game.goal
        keys[(repr(game.hands0), me)] += 1
        by_hand[(tuple(game.hands0[me]), me)].add(perm)
    assert abs(own / n - 0.25) < 4 * math.sqrt(0.1875 / n)          # the goal's own suit keeps its belief 1 time in 4
    assert len(keys) > 0.9 * n                                      # nearly every deal has its own draw
    assert max(len(v) for v in by_hand.values()) == 24              # the player's own hand does not fix the draw


# ---------------------------------------------------------------- diagnostics and scoring
def test_rolling_slope_and_powerlaw():
    assert C.rolling_slope([(0, 1), (250, 2)]) is None
    assert C.rolling_slope([(0, 9), (250, 1), (500, 2), (750, 3)]) == pytest.approx(4)
    pts = [(t, 30 - 80 * (t + 50) ** -0.5) for t in range(0, 1001, 50)]
    f = C.powerlaw_headroom(pts)
    assert f["identified"] and f["alpha"] == pytest.approx(0.5) and f["rinf"] == pytest.approx(30)
    assert f["headroom"] == pytest.approx(30 - pts[-1][1])
    assert not C.powerlaw_headroom([(t, -t) for t in range(0, 1001, 250)])["identified"]


def test_cusum_and_sprt():
    c = C.cusum([0, 0, 3, 3], 0, 0.5, 4)
    assert c["first_up"] == 3 and c["first_down"] is None
    assert C.sprt([2, 2, 2], [0.5] * 3, 2)["decision"] == "still_improving"
    assert C.sprt([0, 0, 0], [0.5] * 3, 2)["decision"] == "saturated"
    assert C.sprt([1, 1], [5, 5], 2)["decision"] == "continue"


def test_saturation_summary_is_json_and_complete():
    import json
    rng = random.Random(0)
    evals = [dict(update=u, kl=0.02, deals=[rng.gauss(u / 100, 50) for _ in range(50)]) for u in range(0, 1001, 250)]
    rows = [dict(update=u, profit=rng.gauss(10, 5), ent=2.0, vf=0.5, ev=0.3) for u in range(1, 1001)]
    s = json.loads(json.dumps(C.saturation_summary(evals, rows)))
    assert len(s["kl_drift"]) == 4 and len(s["trajectory"]) == 20 and s["slope3"][1] is None and s["slope3"][-1] is not None


def test_interval_score_and_predictions():
    assert C.interval_score(0, 4, 2) == 4 and C.interval_score(0, 4, 5) == 24 and C.interval_score(0, 4, -1) == 24
    r = C.score_predictions({"a": dict(lo=0, hi=4, median=2, ref_half=1), "b": dict(lo=0, hi=2, median=1, ref_half=1)},
                            {"a": 3, "b": 0.5})
    assert r["hit_rate"] == 1 and r["mean_is90"] == 3 and r["ref_mean_is90"] == pytest.approx((2 + 40 + 2) / 2)


def test_verdicts_and_intervals():
    assert [C.verdict(c) for c in ([1, 2], [-1, 2], [-2, -1])] == ["yes", "unresolved", "no"]
    assert [C.verdict(c, 2) for c in ([-1, 1], [-3, 1], [-5, -3])] == ["yes", "unresolved", "no"]
    v = [1.0, 2, 3, 4, 5, 6, 7, 8]
    assert C.t_interval(v, 0.95)[1] - 4.5 == pytest.approx(2.3646 * np.std(v, ddof=1) / math.sqrt(8), rel=1e-3)


def test_contrast_refuses_missing_deals():
    prof = {(m, s): {"T_eval": [1.0 + (m == "a")] * 1000} for m in "ab" for s in C.SEEDS}
    assert C.contrast(prof, "a", "b", "T_eval") == [1.0] * 8
    prof[("a", 301)]["T_eval"].pop()
    with pytest.raises(ValueError):
        C.contrast(prof, "a", "b", "T_eval")


def test_every_test_deal_is_reserved_for_this_study():
    import deal_blocks as B
    rows = B.parse(B.REGISTER.read_text())
    for s in C.SEEDS:
        for t in C.DEALS:
            d = C.eval_deals(s, t)
            assert B.confirm_problem(rows, C.STUDY, d[0], d[-1]) is None
    for lo, n in (C.CRN_DEALS, C.BANK_DEALS, (C.GOALBLIND_DEALS[0], 8000), (C.SMOKE_BASE, 200)):
        hit = [r for r in rows if r["first"] <= lo and lo + n - 1 <= r["last"]]
        assert len(hit) == 1 and hit[0]["studies"] == C.STUDY and hit[0]["status"] == "development"


def test_scorer_end_to_end_and_refusals():
    import copy

    import t7766_score as S
    from t7766_synth import synth
    ev, tr, bl = synth()
    assert S.problems(ev, tr, bl) == []
    for i, f in enumerate((lambda e, t, b: e.pop(), lambda e, t, b: e[0]["provenance"].update(commit="unknown"),
                           lambda e, t, b: e[0].update(parity=[19, 20]), lambda e, t, b: t[0].update(base_frozen=False),
                           lambda e, t, b: t[0].update(final_sha256="other"), lambda e, t, b: b[0].update(smoke=True))):
        got = copy.deepcopy((ev, tr, bl))
        f(*got)
        assert S.problems(*got), i
    preds = {k: dict(lo=-5, hi=5, median=0, ref_half=5) for k in S.PRIMARY | S.SECONDARY}
    r = S.summarise(ev, tr, bl, preds)
    assert r["primary"]["P1"]["verdict"] == "yes" and r["primary"]["P2"]["margin"] == 4.23
    assert r["placebo_gate"]["outcome"] == "pass"
    assert r["forecasts"]["n"] == 15 and len(r["saturation"]) == 32
    for v in [*r["primary"].values(), *r["secondary"].values()]:
        assert v["mean"] == pytest.approx(sum(v["seeds"]) / 8)

    four = [[x for x in g if x["seed"] in C.INTERIM] for g in (ev, tr, bl)]
    assert S.problems(*four, C.INTERIM) == [] and S.problems(*four)
    i = S.summarise(*four, preds, C.INTERIM)
    assert i["primary"]["P1"]["verdict"] == "interim" and len(i["primary"]["P1"]["seeds"]) == 4


def test_eval_blocks_are_disjoint_and_reserved():
    seen = [set(C.eval_deals(s, "T_heldout")) for s in C.SEEDS]
    assert len(set.union(*seen)) == 8 * 4000 and min(map(min, seen)) == 2_410_000 and max(map(max, seen)) <= 2_489_999
