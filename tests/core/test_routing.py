"""Expert counts from routing histograms."""

from pathlib import Path

import numpy as np
import pytest

from roofscope.core import (
    routing,
)
from roofscope.core.routing import (
    RoutingWindows,
    distinct_per_step,
    popularity_distinct_experts,
    routing_stats,
    uniform_distinct_experts,
)


def test_routing_stats_on_a_constant_histogram():
    c = np.zeros((4, 3, 8), dtype=np.int64)
    c[:, :, :2] = (
        4  # two experts touched in every layer and step, 4 assignments each
    )
    s = routing_stats(RoutingWindows(c, n_profiled=2))
    assert s["U_mean"] == 2.0 and s["U_P"] == 2.0 and s["U_T"] == 2.0
    assert s["assignments_per_step"] == 8.0
    assert s["imbalance"] == 1.0


def test_windows_split_profiled_and_timed():
    c = np.zeros((5, 1, 4), dtype=np.int64)
    c[:2, 0, 0] = 1  # window P: one expert
    c[2:, 0, :3] = 1  # window T: three experts
    w = RoutingWindows(c, n_profiled=2)
    assert distinct_per_step(w.profiled).mean() == 1.0
    assert distinct_per_step(w.timed).mean() == 3.0


def test_uniform_formula_limits():
    assert uniform_distinct_experts(128, 8, 1) == pytest.approx(8.0)
    assert uniform_distinct_experts(128, 8, 10_000) == pytest.approx(128.0)
    assert uniform_distinct_experts(0, 8, 10) == 0.0


def test_popularity_matches_uniform_for_uniform_independent_tokens():
    """Independent tokens with uniform k-subsets: the popularity estimate is close to the uniform
    formula, and the measured count agrees with both.
    """
    rng = np.random.default_rng(0)
    E, k, N, steps = 32, 4, 6, 4000
    counts = np.zeros((steps, 1, E), dtype=np.int64)
    for s in range(steps):
        for _ in range(N):
            counts[s, 0, rng.choice(E, size=k, replace=False)] += 1
    pop = popularity_distinct_experts(counts, k)[0]
    uni = uniform_distinct_experts(E, k, N)
    measured = distinct_per_step(counts).mean()
    assert pop == pytest.approx(uni, rel=0.01)
    assert measured == pytest.approx(uni, rel=0.01)


def test_dependent_tokens_touch_fewer_experts_than_popularity_predicts():
    """If all N tokens of a pass pick the same experts, U is k, far below the independent estimate."""
    rng = np.random.default_rng(1)
    E, k, N, steps = 32, 4, 8, 2000
    counts = np.zeros((steps, 1, E), dtype=np.int64)
    for s in range(steps):
        counts[s, 0, rng.choice(E, size=k, replace=False)] += N
    assert distinct_per_step(counts).mean() == k
    assert popularity_distinct_experts(counts, k)[0] > 2 * k


def test_routing_ignores_all_zero_dense_layer_rows(tmp_path: Path):
    """Dense layer rows (all zeros) must not dilute distinct experts or assignments."""
    # Layer 0 is dense (all zeros); layers 1..3 are MoE with 4 experts, top_k=2, B=2.
    counts = np.zeros((3, 4, 4), dtype=np.uint16)
    counts[:, 1:, 0] = 2
    counts[:, 1:, 1] = 1
    counts[:, 1:, 2] = 1
    pop_all = routing.popularity_distinct_experts(counts, top_k=2)
    pop_active = routing.popularity_distinct_experts(counts[:, 1:, :], top_k=2)
    assert pop_all[0] == pytest.approx(0.0)
    assert pop_all[1:] == pytest.approx(pop_active)

    path = tmp_path / "r.npz"
    np.savez(path, counts=counts, n_prof=0, n_timed=3, n_steps=3)
    w = routing.RoutingWindows.load(path)
    stats = routing.routing_stats(w)
    assert stats["U_P"] is None
    assert stats["U_T"] == pytest.approx(3.0)
    assert stats["U_mean"] == pytest.approx(3.0)
    assert stats["assignments_per_step"] == pytest.approx(4.0)


def test_routing_empty_counts_returns_safe_values():
    empty = np.zeros((0, 2, 4), dtype=np.int64)
    w = routing.RoutingWindows(counts=empty, n_profiled=0)
    assert routing.routing_stats(w) == {}
    assert list(routing.popularity_distinct_experts(empty, top_k=2)) == [
        0.0,
        0.0,
    ]
