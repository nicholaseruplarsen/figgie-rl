"""Pure checks of the WhiteBox dissection core (scripts/whitebox/wb_core.py): weight-space variants are exact."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/whitebox"))
import wb_core as W  # noqa: E402
from figgie.rl.policy import ActorCritic  # noqa: E402


def _net(seed=0, hidden=32):
    torch.manual_seed(seed)
    net = ActorCritic(obs_dim=85, hidden=hidden, hyper=W.M2_IDX)
    for p in (net.hyp_w.weight, net.hyp_c.weight, net.hyp_c.bias):
        torch.nn.init.normal_(p, std=0.1)
    return net.eval()


def _logits(net, sd, z, x):
    net2 = ActorCritic(obs_dim=85, hidden=net.hidden, hyper=W.M2_IDX)
    net2.load_state_dict(sd)
    return net2._logits(z, x)


def test_decompose_sums_to_logits():
    net = _net()
    z, x = torch.randn(5, 32), torch.rand(5, 85)
    d = W.decompose(net, z, x)
    tot = d["actor"] + d["hyp_c"] + d["per_slot"].sum(1)
    assert torch.allclose(tot, net._logits(z, x), atol=1e-5)


def test_mean_ablation_matches_intact_at_b_bar_and_drops_b_dependence():
    net = _net()
    sd = net.state_dict()
    b_bar = np.random.default_rng(0).random(16)
    aux = dict(b_bar=b_bar, neuron_rank=np.arange(32), neuron_rand=np.arange(32)[::-1])
    z = torch.randn(4, 32)
    x0 = torch.rand(4, 85)
    x0[:, W.M2_IDX] = torch.tensor(b_bar, dtype=torch.float32)
    x1 = x0.clone()
    x1[:, W.M2_IDX] = torch.rand(4, 16)
    for spec in ("mean_hyp_w", "mean_hyp_c", "mean_hyper", "m:rank:3", "m:slot:eb_buy", "m:neur_top:5"):
        v = W.variant_state(sd, spec, 32, aux)
        assert torch.allclose(_logits(net, v, z, x0), net._logits(z, x0), atol=1e-4), spec
    v = W.variant_state(sd, "mean_hyper", 32, aux)
    assert torch.allclose(_logits(net, v, z, x0), _logits(net, v, z, x1), atol=1e-4)


def test_zero_and_rank_variants():
    net = _net()
    sd = net.state_dict()
    z, x = torch.randn(3, 32), torch.rand(3, 85)
    full = W.variant_state(sd, "rank:32", 32)
    assert torch.allclose(_logits(net, full, z, x), net._logits(z, x), atol=1e-4)
    nw = W.variant_state(sd, "no_hyp_w", 32)
    d = W.decompose(net, z, x)
    assert torch.allclose(_logits(net, nw, z, x), d["actor"] + d["hyp_c"], atol=1e-5)


def test_sym_features_shapes_and_plain_prefix():
    x = torch.rand(7, 85)
    f = W.sym_features(x, ())
    assert f.shape == (7, 86) and torch.equal(f[:, 1:], x)
    assert W.sym_features(x, ("time",)).shape[-1] == 86 + 16 * W.PHASES
