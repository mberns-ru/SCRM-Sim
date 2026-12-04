"""Discrete-time Markov chains for the weekly risk drivers.

The generator samples financial stress and capacity utilization from two-state chains with known
transition probabilities; the Bayesian network forecast fits a chain to each driver's history
(geopolitical and regulatory risk come from public data, so their chains are only estimated).
Rows of a transition matrix P are the current state, columns the next week's state.
"""

import numpy as np


def two_state(p_enter: float, p_exit: float) -> np.ndarray:
    """P for a two-state chain (off, on): enter `on` with p_enter a week, leave it with p_exit."""
    return np.array([[1 - p_enter, p_enter], [p_exit, 1 - p_exit]])


def transition_matrix(series_list, states, alpha=0.5) -> np.ndarray:
    """Weekly transition matrix estimated from state sequences: transition counts plus `alpha` in
    every cell (additive smoothing, so a transition never seen is unlikely, not impossible),
    normalized by row. alpha=0 gives the maximum-likelihood estimate."""
    counts = np.full((len(states), len(states)), float(alpha))
    for seq in series_list:
        counts += transition_counts(seq, states)
    rows = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, rows, out=np.full_like(counts, np.nan), where=rows > 0)


def transition_counts(series, states) -> np.ndarray:
    """Number of observed week-to-week transitions from each state (row) to each state (column)."""
    idx = {s: i for i, s in enumerate(states)}
    codes = np.array([idx[s] for s in series])
    counts = np.zeros((len(states), len(states)))
    np.add.at(counts, (codes[:-1], codes[1:]), 1)
    return counts


def stationary(P: np.ndarray) -> np.ndarray:
    """Long-run share of weeks in each state: the pi with pi P = pi and sum(pi) = 1."""
    n = len(P)
    A = np.vstack([P.T - np.eye(n), np.ones(n)])
    b = np.append(np.zeros(n), 1.0)
    return np.linalg.lstsq(A, b, rcond=None)[0]


def mean_dwell(P: np.ndarray) -> np.ndarray:
    """Expected number of consecutive weeks in each state once entered: 1 / (1 - P_ii)
    (the run length is geometric). Infinite for an absorbing state."""
    stay = np.diag(P)
    with np.errstate(divide="ignore"):
        return 1.0 / (1.0 - stay)
