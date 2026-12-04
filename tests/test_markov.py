import numpy as np
import pytest

from risk import markov as mk
from risk import network as net


def test_two_state_rows_sum_to_one():
    P = mk.two_state(0.04, 0.15)
    assert P.shape == (2, 2)
    np.testing.assert_allclose(P.sum(axis=1), 1)


def test_stationary_of_two_state_chain_has_closed_form():
    p_enter, p_exit = 0.015, 0.04
    pi = mk.stationary(mk.two_state(p_enter, p_exit))
    np.testing.assert_allclose(pi, [p_exit / (p_enter + p_exit), p_enter / (p_enter + p_exit)])


def test_stationary_is_invariant_for_a_three_state_chain():
    P = np.array([[0.9, 0.08, 0.02], [0.1, 0.8, 0.1], [0.05, 0.15, 0.8]])
    pi = mk.stationary(P)
    np.testing.assert_allclose(pi @ P, pi, atol=1e-12)
    assert pi.sum() == pytest.approx(1)


def test_mean_dwell_is_geometric_mean_run_length():
    np.testing.assert_allclose(mk.mean_dwell(mk.two_state(0.04, 0.15)), [25, 1 / 0.15])
    assert np.isinf(mk.mean_dwell(np.eye(2))).all()


def test_transition_counts_and_mle():
    seq = ["no", "no", "yes", "yes", "yes", "no"]
    counts = mk.transition_counts(seq, ["no", "yes"])
    np.testing.assert_array_equal(counts, [[1, 1], [1, 2]])
    np.testing.assert_allclose(mk.transition_matrix([seq], ["no", "yes"], alpha=0), [[0.5, 0.5], [1 / 3, 2 / 3]])


def test_unseen_state_has_no_estimate_without_smoothing_and_uniform_with_it():
    seq = ["low", "low", "medium"]
    states = ["low", "medium", "high"]
    assert np.isnan(mk.transition_matrix([seq], states, alpha=0)[2]).all()
    np.testing.assert_allclose(mk.transition_matrix([seq], states, alpha=0.5)[2], 1 / 3)


def test_generator_chains_are_in_ground_truth(ground_truth):
    fin = ground_truth["synthetic_drivers"]["financial_stress"]["by_supplier"]
    assert set(fin) == set(net.SUPPLIERS)
    assert all(0 < v["p_enter"] < 1 and 0 < v["p_exit"] < 1 for v in fin.values())


def test_pooled_capacity_chain_recovers_the_truth(supplier_weekly, ground_truth):
    """1,300 supplier-weeks pin the shared capacity chain down; a check that the generator samples
    the chain it records."""
    cap = ground_truth["synthetic_drivers"]["capacity_util"]
    seqs = [g.sort_values("week")["capacity_util"] for _, g in supplier_weekly.groupby("supplier_id")]
    P = mk.transition_matrix(seqs, net.BN_STATES["capacity_util"], alpha=0)
    assert P[0, 1] == pytest.approx(cap["p_enter"], abs=0.015)
    assert P[1, 0] == pytest.approx(cap["p_exit"], abs=0.05)
