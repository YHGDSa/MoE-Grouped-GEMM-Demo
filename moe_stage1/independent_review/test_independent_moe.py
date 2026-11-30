"""Independent adversarial review tests; no project routing/layout helpers used."""

import math
import sys
from pathlib import Path

import pytest
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from moe.config import MoEConfig
from moe.grouped import grouped_expert_ffn, segment_matmul
from moe.permute import inverse_permutation, permute_tokens, unpermute_tokens
from moe.reference import naive_moe, permute_moe
from moe.routing import route_and_layout, topk_router
from moe.benchmark import run_benchmark

MAX_ERRORS = {"forward": 0.0, "gradient": 0.0}


def record_error(kind, actual, expected):
    if actual.numel():
        err = float((actual - expected).abs().max())
    else:
        err = 0.0
    MAX_ERRORS[kind] = max(MAX_ERRORS[kind], err)
    return err


def python_route(logits, top_k, normalize):
    """Route with Python sorting and explicit softmax, not torch.topk/project code."""
    if logits.shape[0] == 0:
        return torch.empty((0, top_k), dtype=torch.long), torch.empty((0, top_k))
    shifted = logits - logits.max(dim=-1, keepdim=True).values
    probs = shifted.exp() / shifted.exp().sum(dim=-1, keepdim=True)
    ids = []
    for row in probs.detach().cpu().tolist():
        # Random test inputs have no ties. Explicit tie rule is smaller expert id.
        ids.append(sorted(range(len(row)), key=lambda e: (-row[e], e))[:top_k])
    ids = torch.tensor(ids, dtype=torch.long, device=logits.device)
    weights = probs.gather(1, ids)
    if normalize:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    return ids, weights


def simple_moe(x, router, gate, up, down, cfg, injected_logits=None):
    """Independent token/slot/expert loop using explicit sums/einsum."""
    logits = x @ router.transpose(0, 1) if injected_logits is None else injected_logits
    ids, weights = python_route(logits, cfg.top_k, cfg.norm_topk_prob)
    out = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for k in range(cfg.top_k):
            e = int(ids[t, k])
            g = torch.einsum("h,ih->i", x[t], gate[e])
            u = torch.einsum("h,ih->i", x[t], up[e])
            activated = (g * torch.sigmoid(g)) * u
            y = torch.einsum("i,hi->h", activated, down[e])
            out[t] = out[t] + weights[t, k] * y
    return out, ids, weights


def make_inputs(cfg, tokens, seed):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(tokens, cfg.hidden_size, generator=gen)
    router = torch.randn(cfg.num_experts, cfg.hidden_size, generator=gen) * 0.3
    gate = torch.randn(cfg.num_experts, cfg.intermediate_size, cfg.hidden_size, generator=gen) * 0.25
    up = torch.randn(cfg.num_experts, cfg.intermediate_size, cfg.hidden_size, generator=gen) * 0.25
    down = torch.randn(cfg.num_experts, cfg.hidden_size, cfg.intermediate_size, generator=gen) * 0.25
    return x, router, gate, up, down


@pytest.mark.parametrize("seed", [0, 17, 991])
@pytest.mark.parametrize("E,H,I,K,norm,T", [
    (1, 1, 1, 1, True, 1),
    (2, 3, 5, 1, False, 7),
    (2, 3, 5, 2, True, 7),
    (5, 13, 29, 1, True, 37),
    (5, 13, 29, 3, False, 37),
    (8, 17, 11, 2, True, 33),
    (8, 17, 11, 8, False, 19),
    (6, 9, 7, 4, True, 1),
    (4, 32, 17, 2, False, 65),
    (7, 5, 19, 3, True, 23),
])
def test_full_pipeline_against_independent_reference(E, H, I, K, norm, T, seed):
    cfg = MoEConfig(num_experts=E, hidden_size=H, intermediate_size=I, top_k=K,
                    norm_topk_prob=norm)
    x, router, gate, up, down = make_inputs(cfg, T, seed)
    expected, expected_ids, expected_weights = simple_moe(x, router, gate, up, down, cfg)
    args = (x, router, gate, up, down, cfg)
    out_n = naive_moe(*args)
    out_p = permute_moe(*args)

    for actual in (out_n.output, out_p.output):
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
        record_error("forward", actual, expected)

    r = out_p.routing
    assert torch.equal(r.topk_ids, expected_ids)
    torch.testing.assert_close(r.topk_weights, expected_weights, atol=1e-6, rtol=1e-5)
    flat_ids = expected_ids.reshape(-1)
    flat_tokens = torch.arange(T).repeat_interleave(K)
    flat_weights = expected_weights.reshape(-1)
    expected_counts = torch.tensor([int((flat_ids == e).sum()) for e in range(E)])
    expected_offsets = torch.cat((torch.zeros(1, dtype=torch.long), expected_counts.cumsum(0)))
    expected_sort = sorted(range(T * K), key=lambda f: (int(flat_ids[f]), f))
    expected_sort = torch.tensor(expected_sort, dtype=torch.long)
    expected_inv = torch.empty_like(expected_sort)
    for permuted_pos, flat_pos in enumerate(expected_sort.tolist()):
        expected_inv[flat_pos] = permuted_pos

    assert torch.equal(r.flat_ids, flat_ids)
    assert torch.equal(r.flat_token, flat_tokens)
    torch.testing.assert_close(r.flat_weights, flat_weights, atol=1e-6, rtol=1e-5)
    assert torch.equal(r.counts, expected_counts)
    assert torch.equal(r.offsets, expected_offsets)
    assert torch.equal(r.sort_idx, expected_sort)
    assert torch.equal(r.inverse_perm, expected_inv)
    assert torch.equal(r.sort_idx[r.inverse_perm], torch.arange(T * K))
    assert torch.equal(r.inverse_perm[r.sort_idx], torch.arange(T * K))
    expected_x_perm = torch.stack([x[int(flat_tokens[f])] for f in expected_sort.tolist()])
    torch.testing.assert_close(out_p.expert_input, expected_x_perm, atol=0, rtol=0)


@pytest.mark.parametrize("kind", ["empty_experts", "single_expert", "long_tail", "multi_hot", "random_ties_avoided"])
def test_injected_extreme_routing_against_independent_reference(kind):
    E, H, I, K, T = 7, 13, 29, 3, 37
    cfg = MoEConfig(num_experts=E, hidden_size=H, intermediate_size=I, top_k=K,
                    norm_topk_prob=True)
    x, router, gate, up, down = make_inputs(cfg, T, seed=123)
    gen = torch.Generator().manual_seed(456)
    logits = torch.randn(T, E, generator=gen)
    if kind == "empty_experts":
        logits[:, -2:] = -1000.0
    elif kind == "single_expert":
        K = 1
        cfg = MoEConfig(num_experts=E, hidden_size=H, intermediate_size=I, top_k=K,
                        norm_topk_prob=True)
        logits[:, 2] = 50.0
    elif kind == "long_tail":
        K = 1
        cfg = MoEConfig(num_experts=E, hidden_size=H, intermediate_size=I, top_k=K,
                        norm_topk_prob=True)
        logits += torch.tensor([8.0, 4.0, 2.0, 0.0, -1.0, -2.0, -3.0])
    elif kind == "multi_hot":
        logits += torch.tensor([6.0, 5.0, 4.0, -3.0, -3.0, -3.0, -3.0])

    expected, expected_ids, expected_weights = simple_moe(x, router, gate, up, down, cfg, logits)
    args = (x, router, gate, up, down, cfg)
    out_n = naive_moe(*args, router_logits=logits)
    out_p = permute_moe(*args, router_logits=logits)
    for actual in (out_n.output, out_p.output):
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
        record_error("forward", actual, expected)
    assert torch.equal(out_p.routing.topk_ids, expected_ids)
    torch.testing.assert_close(out_p.routing.topk_weights, expected_weights, atol=1e-6, rtol=1e-5)
    if kind == "empty_experts":
        assert torch.equal(out_p.routing.counts[-2:], torch.zeros(2, dtype=torch.long))
    if kind == "single_expert":
        assert torch.equal(out_p.routing.topk_ids, torch.full((T, 1), 2, dtype=torch.long))
        assert int(out_p.routing.counts[2]) == T
    if kind == "long_tail":
        assert int(out_p.routing.counts.max()) > 4 * T * K / E


def test_zero_tokens_pipeline():
    cfg = MoEConfig(num_experts=3, hidden_size=5, intermediate_size=7, top_k=2)
    x, router, gate, up, down = make_inputs(cfg, 0, 9)
    args = (x, router, gate, up, down, cfg)
    for fn in (naive_moe, permute_moe):
        result = fn(*args)
        assert result.output.shape == (0, cfg.hidden_size)
        assert result.routing.counts.tolist() == [0, 0, 0]
        assert result.routing.offsets.tolist() == [0, 0, 0, 0]
        assert result.routing.sort_idx.numel() == 0


def test_layout_and_weighted_scatter_with_hand_built_mapping():
    flat_ids = torch.tensor([2, 0, 2, 1, 2, 0])
    flat_tokens = torch.tensor([0, 0, 1, 1, 2, 2])
    flat_weights = torch.tensor([0.11, 0.23, 0.37, 0.41, 0.53, 0.67])
    x = torch.arange(15, dtype=torch.float32).reshape(3, 5)
    y_flat = torch.arange(30, dtype=torch.float32).reshape(6, 5) + 100
    order = sorted(range(6), key=lambda f: (int(flat_ids[f]), f))
    inv = torch.empty(6, dtype=torch.long)
    for p, f in enumerate(order):
        inv[f] = p

    # Use the explicit helper-level APIs for the hand-built mapping.
    from moe.routing import align_routed_weights, sort_tokens_by_expert
    sort_idx, actual_inv = sort_tokens_by_expert(flat_ids)
    assert sort_idx.tolist() == order
    assert torch.equal(actual_inv, inv)
    assert torch.equal(inverse_permutation(sort_idx), inv)
    x_perm = permute_tokens(x, flat_tokens, sort_idx)
    assert torch.equal(x_perm, torch.stack([x[int(flat_tokens[f])] for f in order]))
    aligned_w = align_routed_weights(flat_weights, sort_idx)
    assert torch.equal(aligned_w, flat_weights[sort_idx])
    y_perm = torch.stack([y_flat[f] for f in order])
    assert torch.equal(y_perm[inv], y_flat)
    out = unpermute_tokens(y_perm * aligned_w[:, None], flat_tokens, sort_idx, 3)
    expected = torch.zeros_like(x)
    for f in range(6):
        expected[int(flat_tokens[f])] += flat_weights[f] * y_flat[f]
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


@pytest.mark.parametrize("offsets", [
    torch.tensor([0, 0, 3, 3, 5, 8]),
    torch.zeros(6, dtype=torch.long),
])
def test_grouped_gemm_and_ffn_independent(offsets):
    E, H, I = 5, 7, 11
    n = int(offsets[-1])
    gen = torch.Generator().manual_seed(77)
    x = torch.randn(n, H, generator=gen)
    weight = torch.randn(E, I, H, generator=gen)
    gate = torch.randn(E, I, H, generator=gen)
    up = torch.randn(E, I, H, generator=gen)
    down = torch.randn(E, H, I, generator=gen)
    actual = segment_matmul(x, offsets, weight)
    expected = torch.empty(n, I)
    for e in range(E):
        lo, hi = int(offsets[e]), int(offsets[e + 1])
        if hi > lo:
            expected[lo:hi] = torch.einsum("nh,oh->no", x[lo:hi], weight[e])
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)

    actual_ffn = grouped_expert_ffn(x, offsets, gate, up, down)
    expected_ffn = torch.empty(n, H)
    for e in range(E):
        lo, hi = int(offsets[e]), int(offsets[e + 1])
        if hi > lo:
            g = torch.einsum("nh,ih->ni", x[lo:hi], gate[e])
            u = torch.einsum("nh,ih->ni", x[lo:hi], up[e])
            expected_ffn[lo:hi] = torch.einsum("ni,hi->nh", g * torch.sigmoid(g) * u, down[e])
    torch.testing.assert_close(actual_ffn, expected_ffn, atol=2e-5, rtol=2e-4)


@pytest.mark.parametrize("K,norm", [(1, True), (2, True), (3, False)])
def test_gradients_against_independent_reference(K, norm):
    cfg = MoEConfig(num_experts=3, hidden_size=4, intermediate_size=6, top_k=K,
                    norm_topk_prob=norm)
    x, router, gate, up, down = make_inputs(cfg, 5, 808)
    inputs = [v.clone().requires_grad_(True) for v in (x, router, gate, up, down)]
    expected, _, _ = simple_moe(*inputs, cfg)
    expected_loss = expected.square().mean()
    expected_grads = torch.autograd.grad(expected_loss, inputs)

    for fn in (naive_moe, permute_moe):
        actual_inputs = [v.detach().clone().requires_grad_(True) for v in (x, router, gate, up, down)]
        actual = fn(*actual_inputs, cfg).output
        actual_loss = actual.square().mean()
        actual_grads = torch.autograd.grad(actual_loss, actual_inputs)
        for a, e in zip(actual_grads, expected_grads):
            torch.testing.assert_close(a, e, atol=3e-5, rtol=3e-4)
            record_error("gradient", a, e)


@pytest.mark.parametrize("injected", [False, True])
def test_norm_true_k1_must_sum_to_one(injected):
    cfg = MoEConfig(num_experts=4, hidden_size=3, intermediate_size=2, top_k=1,
                    norm_topk_prob=True)
    x = torch.zeros(1, 3)
    router = torch.zeros(4, 3)
    if injected:
        gate = torch.zeros(4, 2, 3)
        up = torch.zeros(4, 2, 3)
        down = torch.zeros(4, 3, 2)
        r = permute_moe(x, router, gate, up, down, cfg,
                        router_logits=torch.zeros(1, 4)).routing
        weights = r.topk_weights
    else:
        weights, _ = topk_router(x, router, cfg)
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones(1), atol=1e-7, rtol=0)


def test_norm_false_k1_retains_full_softmax_probability():
    cfg = MoEConfig(num_experts=4, hidden_size=3, intermediate_size=2, top_k=1,
                    norm_topk_prob=False)
    weights, _ = topk_router(torch.zeros(1, 3), torch.zeros(4, 3), cfg)
    torch.testing.assert_close(weights, torch.full((1, 1), 0.25), atol=1e-7, rtol=0)


def test_real_router_benchmark_must_not_claim_single_hot_load():
    cfg = MoEConfig(num_experts=8, hidden_size=8, intermediate_size=12, top_k=1)
    report = run_benchmark(cfg, 256, "single_hot", seed=4, warmup=0, iters=1,
                           use_layer_router=True)
    if report["load_mode"] == "single_hot":
        assert report["load_stats"]["max"] >= 0.8 * 256


def pytest_sessionfinish(session, exitstatus):
    print("\nINDEPENDENT_MAX_ABSOLUTE_ERRORS", MAX_ERRORS)
