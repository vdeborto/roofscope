"""Which experts a pass touches: statistics of the routing histograms.

The routing counter (`roofscope.engine.vllm.routing_counter`) writes, for every forward pass of a
measured point, a histogram `counts[step, layer, expert]`: how many (token, choice) pairs the router
sent to each expert. The expert weights a pass reads, and hence the expert term of the roofline,
depend on the number of **distinct** experts the pass touches in each layer,

    U[step, layer] = #{e : counts[step, layer, e] > 0}.

This module turns histograms into that count and compares it with two predictions that treat the
N tokens of a pass as independent:

- **uniform**: each token picks a uniform k-subset of the E experts, so
  E[U] = E (1 - (1 - k/E)^N)  (`uniform_distinct_experts`);
- **popularity**: each token picks expert e with the frequency rho_e measured in the run, so
  E[U] = sum_e 1 - (1 - rho_e)^N  (`popularity_distinct_experts`).

Measured U below the popularity prediction means the tokens of a pass are dependent (a canvas's
positions route alike); popularity below uniform means some experts are more popular than others.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

Counts = npt.NDArray[np.int64]  # [steps, layers, experts]


def uniform_distinct_experts(
    num_experts: int, top_k: int, num_tokens: float
) -> float:
    """Expected distinct experts touched by `num_tokens` tokens, each picking a uniform
    `top_k`-subset of `num_experts` (independent uniform routing).
    """
    if num_experts <= 0:
        return 0.0
    return num_experts * (1 - (1 - top_k / num_experts) ** num_tokens)


def distinct_per_step(counts: Counts) -> npt.NDArray[np.int64]:
    """U[step, layer]: the number of experts with at least one assignment."""
    return (counts > 0).sum(-1)


def _active_layers(counts: Counts) -> Counts:
    """Drop all-zero layer rows (dense layers in hybrid MoE models)."""
    if counts.ndim != 3 or counts.shape[1] == 0:
        return counts
    active = counts.sum(axis=(0, 2)) > 0
    return counts[:, active, :] if active.any() else counts


def popularity_distinct_experts(
    counts: Counts, top_k: int
) -> npt.NDArray[np.float64]:
    """Per layer, the expected distinct experts under measured frequencies.

    With M tokens in the run, n_e of which chose expert e, the probability that
    none of N new tokens chooses e is estimated by C(M - n_e, N) / C(M, N),
    which is unbiased for independent tokens (the plug-in (1 - n_e/M)^N is
    biased high, being convex in the frequency). N is the mean number of tokens
    per pass, read from the histogram.
    """
    if counts.shape[0] == 0 or top_k <= 0:
        return np.zeros(counts.shape[1], dtype=np.float64)
    c = counts.astype(np.float64)
    # Per layer: mean tokens per pass and total tokens across all steps.
    tokens_per_step = c.sum(-1) / top_k  # [steps, layers]
    tokens_per_pass = tokens_per_step.mean(0, keepdims=True).T  # [layers, 1]
    total_tokens = tokens_per_step.sum(0, keepdims=True).T  # [layers, 1]
    chose_e = c.sum(0)  # [layers, experts]

    def log_factorial(x: npt.NDArray[np.float64] | float) -> Any:
        return np.vectorize(math.lgamma)(np.asarray(x) + 1.0)

    has_tokens = tokens_per_pass > 0
    ok = has_tokens & (total_tokens - chose_e >= tokens_per_pass)
    safe_tot = np.where(has_tokens, total_tokens, 1.0)
    safe_n = np.where(has_tokens, tokens_per_pass, 0.0)
    none_choose = np.where(
        ok,
        np.exp(
            log_factorial(np.maximum(safe_tot - chose_e, 0.0))
            - log_factorial(np.maximum(safe_tot - chose_e - safe_n, 0.0))
            - log_factorial(safe_tot)
            + log_factorial(np.maximum(safe_tot - safe_n, 0.0))
        ),
        np.where(has_tokens, 0.0, 1.0),
    )
    return (1.0 - none_choose).sum(-1)


@dataclass(frozen=True)
class RoutingWindows:
    """A point's routing histogram, split into profiled (P) and timed (T)."""

    counts: Counts  # [steps, layers, experts]; P first, then T
    n_profiled: int

    @classmethod
    def load(cls, path: Any) -> RoutingWindows:
        """Load routing histograms and profiled count from an `.npz` file."""
        with np.load(path) as z:
            return cls(z["counts"].astype(np.int64), int(z["n_prof"]))

    @property
    def profiled(self) -> Counts:
        """Routing counts recorded during the profiled window."""
        return self.counts[: self.n_profiled]

    @property
    def timed(self) -> Counts:
        """Routing counts recorded during the timed window."""
        if self.counts.shape[0] > self.n_profiled:
            return self.counts[self.n_profiled :]
        return self.counts


def routing_stats(windows: RoutingWindows) -> dict[str, Any]:
    """Summary of one point's routing: U per window, per layer, and load.

    Dense layers (all-zero rows in hybrid MoE histograms) are excluded from the
    layer averages so `U_mean`, `U_P`, `U_T`, and `assignments_per_step` reflect
    only active MoE layers. Returns an empty dict when the histogram has no
    steps.
    """
    c_raw = windows.counts
    if c_raw.shape[0] == 0:
        return {}
    c = _active_layers(c_raw)
    n_prof = windows.n_profiled
    U = distinct_per_step(c)
    assignments = c.sum(-1)  # tokens x top-k, per step and active layer
    touched = c[c > 0]
    has_prof = n_prof > 0 and c.shape[0] > 0
    has_timed = c.shape[0] > n_prof
    imbalances = [
        float(row.max() / row[row > 0].mean())
        for step in c
        for row in step
        if (row > 0).any()
    ]
    return {
        "steps": int(c.shape[0]),
        "n_prof": n_prof,
        "U_mean": float(U.mean()),
        "U_P": float(U[:n_prof].mean()) if has_prof else None,
        "U_T": float(U[n_prof:].mean()) if has_timed else None,
        "U_per_layer": U.mean(0).tolist(),
        "U_per_step": U.mean(1).tolist(),
        "U_layer_std_over_steps": U.std(0).tolist(),
        "assignments_per_step": float(assignments.mean()),
        "load_quantiles": (
            np.quantile(touched, [0.1, 0.25, 0.5, 0.75, 0.9, 0.99]).tolist()
            if touched.size
            else []
        ),
        "load_mean": float(touched.mean()) if touched.size else 0.0,
        "load_max": int(touched.max()) if touched.size else 0,
        # Per layer and step: busiest expert's load over mean load of touched.
        "imbalance": float(np.mean(imbalances)) if imbalances else 0.0,
    }
