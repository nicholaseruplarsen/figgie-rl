"""Opponent-hand belief (figgie/pbs.py) and its PyTorch and JAX policies: targets, valuation, loss, leakage, training."""
import random

import numpy as np
import pytest
from test_c_engine import Reference

from figgie import engine, pbs

torch = pytest.importorskip("torch")
jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from figgie import jax_env as fj  # noqa: E402
from figgie.selfplay import jax_run, pbs_jax, pbs_torch  # noqa: E402
from figgie.selfplay.c_torch import Rollout  # noqa: E402

HIDDEN = 16


def random_hands(rng, n):
    """n deals: hands [n, 4, 4], goal suits and suit sizes."""
    decks = rng.integers(12, size=n)
    piles = [rng.permutation(np.repeat(np.arange(4), fj.DECKS[d])).reshape(4, 10) for d in decks]
    return np.array([[np.bincount(h, minlength=4) for h in p] for p in piles]), fj.DECK_GOAL[decks], fj.DECKS[decks]


def policy(seed=0, trained=True):
    """A policy whose zero-initialised parts are randomised, so that the belief really reaches the logits."""
    torch.manual_seed(seed)
    net = pbs_torch.PBSPolicy(HIDDEN)
    if trained:
        for p in [*net.hyper.parameters(), net.slot_proj.weight]:
            torch.nn.init.normal_(p, std=0.05)
    return net


# ---- targets

def test_targets_conserve_cards_and_are_seat_relative():
    rng = np.random.default_rng(0)
    hands, goal, deck = random_hands(rng, 200)
    seat = rng.integers(4, size=200)
    t = pbs.targets(np, hands, seat, goal)
    own = hands[np.arange(200), seat]
    np.testing.assert_allclose(t["opp_counts"].sum(1) * 10 + own, deck)                 # suit totals
    np.testing.assert_allclose(t["opp_counts"].sum(2), 1.0)                             # ten cards each at the deal
    assert (t["p_goal"].argmax(-1) == goal).all() and (t["p_goal"].sum(-1) == 1).all()
    for i in range(200):
        for k in range(3):
            np.testing.assert_allclose(t["opp_counts"][i, k] * 10, hands[i, (seat[i] + 1 + k) % 4])
    for r in range(4):                                       # turning the table leaves every target unchanged
        turned = pbs.targets(np, np.roll(hands, r, axis=1), (seat + r) % 4, goal)
        for k in t:
            np.testing.assert_array_equal(t[k], turned[k])


def test_threat_edges():
    opp = np.array([[5, 4, 0, 6], [1, 2, 0, 0], [2, 2, 0, 1]])
    np.testing.assert_array_equal(pbs.threat(np, np.array([5, 5, 0, 7]), opp), [1, 0, 1, 0])   # tie, ahead, 0-0, ahead
    np.testing.assert_array_equal(pbs.threat(np, np.array([4, 4, 1, 5]), opp), [1, 1, 0, 1])   # behind, tie, ahead, behind
    np.testing.assert_array_equal(pbs.threat(np, np.array([5, 5, 0, 7]), opp, majority=5), [1, 0, 0, 1])


def test_all_namespaces_agree():
    rng = np.random.default_rng(1)
    hands, goal, _ = random_hands(rng, 50)
    seat = rng.integers(4, size=50)
    raw = rng.normal(size=(50, 20)).astype(np.float32)
    want = pbs.targets(np, hands, seat, goal)
    t = pbs.targets(torch, *map(torch.from_numpy, (hands, seat, goal)))
    j = pbs.targets(jnp, *map(jnp.asarray, (hands, seat, goal)))
    for k in want:
        np.testing.assert_allclose(t[k].numpy(), want[k], atol=1e-6)
        np.testing.assert_allclose(np.asarray(j[k]), want[k], atol=1e-6)
    loss = float(pbs.losses(np, raw, want)[0])
    assert float(pbs.losses(torch, torch.from_numpy(raw), t)[0]) == pytest.approx(loss, abs=1e-5)
    assert float(pbs.losses(jnp, jnp.asarray(raw), j)[0]) == pytest.approx(loss, abs=1e-5)


# ---- valuation

def value(own, opp, threat_p, tau=0.3, p_goal=1.0):
    """Buy and sell value of suit 0."""
    own4, counts = np.array([own, 2.0, 2.0, 2.0]), np.zeros((3, 4))
    counts[:, 0] = opp
    logit = np.full(4, np.log(threat_p / (1 - threat_p)))
    buy, sell = pbs.marginal_values(np, own4, np.array([p_goal, 0, 0, 0]), counts, logit, tau)
    return buy[0], sell[0]


def test_a_card_is_worth_the_bonus_only_where_it_moves_the_majority():
    tie_break, _ = value(4, [4, 0, 0], 0.9)          # 8 cards, tied 4-4: the fifth card turns half the $120 into all
    hopeless, _ = value(1, [6, 1, 0], 0.999)         # one card against six
    sure, last = value(7, [1, 1, 1], 0.001)
    assert 60 < tie_break <= 70 and hopeless < 11
    assert sure == pytest.approx(10) and last == pytest.approx(10)        # 7 against at most 3: only the $10 a card pays
    assert value(4, [4, 0, 0], 0.9, p_goal=0.0) == (0, 0)
    assert value(0, [4, 3, 1], 0.9)[1] == 0                               # nothing to sell


def test_pot_share_is_monotone_and_bounded():
    rng = np.random.default_rng(2)
    own, opp, logit = rng.integers(0, 9, (500, 4)) * 1.0, rng.uniform(0, 8, (500, 3, 4)), rng.normal(0, 4, (500, 4))
    s = np.stack([pbs.pot_share(np, own * 0 + k, own, opp, logit, 1.5) for k in range(9)])
    assert (np.diff(s, axis=0) >= -1e-12).all() and (s >= 0).all() and (s <= 1).all()
    assert (s[0] == 0).all() and (s[6:] == 1).all()
    more = np.stack([pbs.pot_share(np, own * 0 + k, own, opp, logit + 1, 1.5) for k in range(9)])
    assert (more <= s + 1e-12).all()                                      # a likelier threat never raises my share


def test_slots_read_the_best_ask():
    obs, raw = np.zeros(85), np.zeros(20)
    obs[0] = 0.4
    raw[0], raw[4] = 20.0, 0.4                      # suit 0 is the goal suit and one opponent holds four
    assert pbs.valuation_slots(np, obs, raw, 0.5)[12] == 0                # nobody asks
    obs[32], obs[36] = 20 / 30, 12 / 30
    out = pbs.valuation_slots(np, obs, raw, 0.5)
    assert out[4] * 30 > 12 and out[12] * 10 == pytest.approx(out[4] * 30 - 12)


def test_perfect_prediction_has_no_loss_and_weights_drop_rows():
    rng = np.random.default_rng(3)
    hands, goal, _ = random_hands(rng, 8)
    t = pbs.targets(np, hands, np.zeros(8, int), goal)
    raw = np.concatenate([60 * t["p_goal"], t["opp_counts"].reshape(8, 12), 60 * (2 * t["opp_max_threat"] - 1)], -1)
    assert pbs.losses(np, raw, t)[0] < 1e-9
    raw[0] += 1 + np.arange(20)
    weight = np.ones(8)
    assert pbs.losses(np, raw, t, weight=weight)[0] > 1e-3
    weight[0] = 0
    assert pbs.losses(np, raw, t, weight=weight)[0] < 1e-9
    total, p = pbs.losses(np, raw, t, pbs.PBSLossConfig(0.25, 2.0, 3.0))
    assert total == pytest.approx(0.25 * (p["goal_ce"] + 2 * p["count_huber"] + 3 * p["threat_bce"]))


# ---- networks

def test_torch_and_jax_policies_agree_and_counts_add_up():
    net, rng = policy(), np.random.default_rng(4)
    obs, h = rng.uniform(0, 1, (32, 85)).astype(np.float32), rng.normal(size=(32, HIDDEN)).astype(np.float32)
    mask = rng.random((32, 257)) < 0.5
    obs[:, :4] = rng.integers(0, 4, (32, 4)) / 10
    with torch.no_grad():
        a = net(*map(torch.from_numpy, (obs, h, mask)))
    b = pbs_jax.forward(jax_run.from_torch(net.state_dict()), obs, h, mask)
    for x, y in zip(a, b):
        np.testing.assert_allclose(x.numpy(), np.asarray(y), atol=2e-5)
    counts = pbs.split(a[2])[1].numpy()
    assert (counts >= 0).all()
    np.testing.assert_allclose(counts.sum((1, 2)) + obs[:, :4].sum(1), 4.0, atol=1e-5)


def test_a_new_policy_is_its_actor_critic():
    net = policy(trained=False)
    obs, h, mask = torch.rand(8, 85), torch.randn(8, HIDDEN), torch.ones(8, 257, dtype=torch.bool)
    logits, v, _, h2 = net(obs, h, mask)
    want, v2, h3 = net.ac.step(obs, h, mask)
    assert torch.equal(logits, want) and torch.equal(v, v2) and torch.equal(h2, h3)


def test_rl_gradient_never_trains_the_belief_head():
    net = policy()
    logits, v, _, _ = net(torch.rand(8, 85), torch.randn(8, HIDDEN), torch.ones(8, 257, dtype=torch.bool))
    (logits.log_softmax(-1)[:, 0].sum() + v.sum()).backward()
    assert net.head.lin.weight.grad is None
    assert net.slots.log_tau.grad.abs() > 0 and net.hyper.w.weight.grad.abs().sum() > 0


# ---- leakage

def twin_games(seed, viewer):
    """Two deals with the viewer's hand in common and different opponent hands and decks."""
    rng = np.random.default_rng(seed)
    hand = np.array([3, 2, 3, 2])
    out = []
    for deck in rng.choice(12, 2, replace=False):
        rest = rng.permutation(np.repeat(np.arange(4), fj.DECKS[deck] - hand)).reshape(3, 10)
        hands = np.insert(np.array([np.bincount(p, minlength=4) for p in rest]), viewer, hand, axis=0)
        out.append((int(deck), hands))
    return out


def test_hidden_hands_cannot_reach_the_policy():
    """Same public history and own hand, different hidden hands: the viewer's outputs are the same bits all game long,
    in PyTorch on the Python rules and in JAX on the JAX rules, while the training targets do differ."""
    net = policy()
    w = jax_run.from_torch(net.state_dict())
    fwd, observe, turn = jax.jit(pbs_jax.forward), jax.jit(fj.observe), jax.jit(fj.turn)
    trades = label_diffs = 0
    for seed in range(3):
        viewer, rng = seed, np.random.default_rng(100 + seed)
        refs, states = [], []
        for deck, hands in twin_games(seed, viewer):
            g = engine.Game(None, 0, deck=deck)
            g.hands, g.hands0 = hands.tolist(), hands.tolist()
            refs.append(Reference(g, random.Random(0), [None] * 4, (0.5, 0.995, 0.0, 0.1)))
            pile = np.concatenate([np.repeat(np.arange(4), h) for h in hands])
            states.append(fj.deal(jnp.int32(deck), jnp.asarray(pile), jnp.arange(4)))
        h_t, h_j = [torch.zeros(1, HIDDEN)] * 2, [jnp.zeros((1, HIDDEN))] * 2
        for p in refs[0].turns():
            refs[1].g.tick = refs[0].g.tick
            seen, outs = [r.observe(p) for r in refs], []
            for i in range(2):
                states[i], j_obs, j_mask, _ = observe(states[i], p)
                if p == viewer:
                    with torch.no_grad():
                        t = net(torch.from_numpy(seen[i][0])[None], h_t[i], torch.from_numpy(seen[i][1])[None])
                    j = fwd(w, j_obs[None], h_j[i], j_mask[None])
                    h_t[i], h_j[i] = t[3], j[3]
                    outs.append([np.asarray(x).tobytes() for x in (*t, *j)])
            if p == viewer:
                assert outs[0] == outs[1]
                lab = [pbs_jax.labels(jax.tree.map(lambda x: x[None], s), jnp.array([p])) for s in states]
                label_diffs += not np.array_equal(lab[0]["opp_counts"], lab[1]["opp_counts"])
            both = seen[0][1] & seen[1][1]                        # an action both hidden worlds allow
            takes = np.flatnonzero(both[249:]) + 249
            a = int(rng.choice(takes if len(takes) and rng.random() < 0.3 else np.flatnonzero(both)))
            n = len(refs[0].g.trades)
            for i in range(2):
                refs[i].play(p, a)
                states[i] = turn(states[i], p, a)
            trades += len(refs[0].g.trades) - n
            assert refs[0].g.trades == refs[1].g.trades
    assert trades > 50 and label_diffs > 100


# ---- rollouts and training

def value_only(logits, value, data):
    """A stand-in RL objective."""
    return 1e-3 * (value ** 2).mean() + 1e-3 * (logits * data["mask"])[..., 0].mean() ** 2


def check_labels(d):
    """Recorded targets agree with the row's own observation, deck and goal."""
    own = np.round(d["obs"][..., :4] * 10)
    opp = np.round(d["opp_counts"] * 10)
    np.testing.assert_array_equal(opp.sum(-2) + own, fj.DECKS[d["deck"]])
    np.testing.assert_array_equal(d["opp_max_threat"], opp.max(-2) >= own)
    np.testing.assert_array_equal(d["p_goal"].argmax(-1), d["goal"])


def test_torch_rollout_labels_and_training():
    net = policy()

    def collect(label, chunks):
        torch.manual_seed(5)
        r = Rollout(net, 4, 500, device="cpu", seed=3, label=label)
        out = []
        for _ in range(chunks):
            d = r.collect()
            out.append((r.start_state.clone(), {k: v.clone() for k, v in d.items()}))
        return out

    plain, labelled = collect(None, 2), collect(pbs_torch.labels, 2)            # a game is 960 rows: crosses a restart
    for (_, a), (_, b) in zip(plain, labelled):
        assert "opp_counts" not in a
        for k in a:                                                             # labels change nothing in the rollout
            assert torch.equal(a[k], b[k]), k
        check_labels({k: v.numpy() for k, v in b.items()})
    h0, d = labelled[1]
    assert d["done"].any()
    logits, value, raw = pbs_torch.unroll(net, d, h0)
    np.testing.assert_allclose(value.detach().numpy(), d["value"].numpy(), atol=1e-4)
    np.testing.assert_allclose(raw.detach().numpy(), d["belief"].numpy(), atol=1e-4)
    d = {k: v[:40] for k, v in d.items()}
    opt, losses = torch.optim.Adam(net.parameters(), lr=3e-3), []
    for _ in range(15):
        loss, _ = pbs_torch.co_training_loss(net, d, h0, value_only)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
    assert losses[-1] < 0.95 * losses[0]


def test_jax_rollout_labels_and_training():
    optax = pytest.importorskip("optax")
    w = jax_run.from_torch(policy().state_dict())
    start = jax_run.init(jax.random.PRNGKey(0), 4, HIDDEN)
    _, plain = jax_run.collect(w, start, 1000, forward=pbs_jax.forward)
    carry, d = jax_run.collect(w, start, 1000, forward=pbs_jax.forward, label=pbs_jax.labels)
    assert "opp_counts" not in plain and bool(d["done"].any())
    for k in plain:
        np.testing.assert_array_equal(np.asarray(plain[k]), np.asarray(d[k]), err_msg=k)
    check_labels({k: np.asarray(v) for k, v in d.items()})
    _, value, raw = jax.jit(pbs_jax.unroll)(w, d, start["h"])                   # whole rollout, restart included
    np.testing.assert_allclose(np.asarray(value), np.asarray(d["value"]), atol=1e-4)
    np.testing.assert_allclose(np.asarray(raw), np.asarray(d["belief"]), atol=1e-4)
    h0 = carry["h"]
    _, d = jax_run.collect(w, carry, 40, forward=pbs_jax.forward, label=pbs_jax.labels)
    tx = optax.adam(3e-3)
    update, state, losses = pbs_jax.make_update(tx, value_only), tx.init(w), []
    for _ in range(15):
        w, state, stats = update(w, state, d, h0)
        losses.append(float(stats["loss"]))
    assert all(bool(jnp.isfinite(v).all()) for v in w.values()) and losses[-1] < 0.95 * losses[0]
