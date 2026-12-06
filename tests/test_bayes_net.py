"""Tests for the Bayesian network (risk/bayes_net.py), checked against the ground truth."""

import numpy as np

from risk import bayes_net as bn
from risk import network as net


def test_cpts_recovered_where_data_is_plentiful(fitted, supplier_weekly, ground_truth):
    model, _ = fitted
    cmp = bn.compare_to_truth(model, supplier_weekly, ground_truth)
    assert len(cmp) == sum(len(v) for v in ground_truth["cpts_p_yes"].values())
    well_observed = cmp[cmp["n_rows"] >= 100]
    assert len(well_observed) >= 10
    assert well_observed["abs_error"].max() < 0.05, well_observed.sort_values("abs_error").tail()


def test_true_trigger_probabilities_match_the_generator(fitted, ground_truth):
    _, params = fitted
    table = bn.noisy_or_table(params, ground_truth)
    true = table.set_index(["event", "driver"])["true_p_trigger"]
    assert abs(true[(net.BN_LABELS["supply_disruption"], "Natural hazard = yes")] - 0.12) < 1e-9
    assert abs(true[(net.BN_LABELS["quality_failure"], "Regulatory risk (FDA) = high")] - 0.06) < 1e-9
    assert table["true_p_trigger"].notna().all()


def test_noisy_or_is_monotone(fitted):
    model, _ = fitted
    p = lambda **ev: bn.cpd_p_yes(model, "supply_disruption", **ev)  # noqa: E731
    base = dict(geopolitical_risk="low", natural_hazard="no", financial_stress="no", regulatory_risk="low")
    assert p(**base) < p(**{**base, "geopolitical_risk": "high"})
    assert p(**{**base, "geopolitical_risk": "high"}) < p(
        geopolitical_risk="high", natural_hazard="yes", financial_stress="yes", regulatory_risk="high")
    q = lambda **ev: bn.cpd_p_yes(model, "quality_failure", **ev)  # noqa: E731
    assert q(quality_audit="pass", capacity_util="normal", regulatory_risk="low") < q(
        quality_audit="fail", capacity_util="high", regulatory_risk="high")


def test_mitigations_reduce_risk(fitted):
    model, _ = fitted
    assert bn.p_yes(model, "late_short_delivery", {"dual_sourced": "yes"}) < bn.p_yes(
        model, "late_short_delivery", {"dual_sourced": "no"})
    assert bn.p_yes(model, "downstream_stockout", {"visibility": "yes"}) < bn.p_yes(
        model, "downstream_stockout", {"visibility": "no"})


def test_evidence_effects_on_links(fitted):
    model, _ = fitted
    nodes, edges = bn.evidence_effects(model)
    assert all(v == 0 for v in edges.values()) and all(abs(p - p0) < 1e-12 for p, p0 in nodes.values())
    nodes, edges = bn.evidence_effects(model, {"geopolitical_risk": "high"})
    p, p0 = nodes["supply_disruption"]
    assert edges[("geopolitical_risk", "supply_disruption")] > 0
    assert np.isclose(edges[("geopolitical_risk", "supply_disruption")], p - p0)  # sole evidence: the whole change
    assert edges[("supply_disruption", "late_short_delivery")] > 0
    assert edges[("natural_hazard", "supply_disruption")] == 0
    _, edges = bn.evidence_effects(model, {"dual_sourced": "yes"})
    assert edges[("dual_sourced", "late_short_delivery")] < 0
    dot = bn.to_dot({"dual_sourced": "yes"}, bn.evidence_effects(model, {"dual_sourced": "yes"}))
    assert bn.DOWN in dot and bn.UP not in dot


def test_diagnosis_ranks_disruption_above_drivers(fitted):
    model, _ = fitted
    diag = bn.diagnose(model).set_index("variable")
    assert diag.loc["supply_disruption", "lift"] > diag.loc["geopolitical_risk", "lift"].max()


def test_sensitivity_covers_the_parents_and_is_sorted(fitted):
    model, _ = fitted
    sens = bn.sensitivity(model, "supply_disruption")
    assert set(sens["variable"]) == set(bn.bn_parents("supply_disruption"))
    assert (sens["swing"] >= 0).all() and sens["swing"].is_monotonic_decreasing
    assert (sens["p_low"] <= sens["p_base"] + 1e-12).all() and (sens["p_base"] <= sens["p_high"] + 1e-12).all()


def test_holdout_forecast_scores(supplier_weekly):
    pred = bn.holdout_forecast(supplier_weekly)
    assert len(pred) == len(net.SUPPLIERS) * bn.HOLDOUT_WEEKS
    assert pred["p"].between(0, 1).all()
    scores = bn.brier_scores(pred)
    assert 0 <= scores["brier"] < 0.25 and scores["events"] == int(pred["y"].sum())
    cal = bn.calibration(pred)
    assert cal["n"].sum() == len(pred)


def test_handoff_shapes_and_ranges(handoff):
    p_dis, p_q, summary = handoff
    assert list(p_dis.index) == net.SUPPLIERS and p_dis.shape[1] == 52
    assert ((p_dis.to_numpy() >= 0) & (p_dis.to_numpy() <= 1)).all()
    assert ((p_q.to_numpy() >= 0) & (p_q.to_numpy() <= 1)).all()
    assert set(summary["supplier_id"]) == set(net.SUPPLIERS)


def test_shocks_raise_only_the_shocked_supplier(fitted, supplier_weekly, handoff):
    model, _ = fitted
    p_dis, p_q, _ = handoff
    shocked, _, _ = bn.handoff(model, supplier_weekly, net.HORIZON_START,
                               overrides={"SUP_API_A": {"geopolitical_risk": "high"}})
    assert shocked.loc["SUP_API_A"].mean() > p_dis.loc["SUP_API_A"].mean()
    np.testing.assert_allclose(shocked.loc["SUP_EXC"], p_dis.loc["SUP_EXC"])
    pess, pess_q, _ = bn.handoff(model, supplier_weekly, net.HORIZON_START, overrides=bn.pessimistic_overrides(["SUP_EXC"]))
    assert (pess.loc["SUP_EXC"] >= p_dis.loc["SUP_EXC"] - 1e-12).all()
    assert pess_q.loc["SUP_EXC"].mean() > p_q.loc["SUP_EXC"].mean()


def test_markov_forecast_rows_are_distributions(supplier_weekly):
    for driver in bn.FORECAST_DRIVERS:
        f = bn.driver_forecast(supplier_weekly, "SUP_INT", driver, 52)
        np.testing.assert_allclose(f.sum(axis=1), 1)
