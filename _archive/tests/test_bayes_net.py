import numpy as np

from risk import bayes_net as bn
from risk import network as net


def test_cpts_recovered_where_data_is_plentiful(fitted, supplier_weekly, ground_truth):
    model, _ = fitted
    cmp = bn.compare_to_truth(model, supplier_weekly, ground_truth)
    well_observed = cmp[cmp["n_rows"] >= 100]
    assert len(well_observed) >= 10
    assert well_observed["abs_error"].max() < 0.05, well_observed.sort_values("abs_error").tail()


def test_noisy_or_is_monotone(fitted):
    model, _ = fitted
    p = lambda **ev: bn.cpd_p_yes(model, "supply_disruption", **ev)  # noqa: E731
    base = dict(geopolitical_risk="low", natural_hazard="no", financial_stress="no")
    assert p(**base) < p(**{**base, "geopolitical_risk": "high"})
    assert p(**{**base, "geopolitical_risk": "high"}) < p(geopolitical_risk="high", natural_hazard="yes", financial_stress="yes")
    q = lambda **ev: bn.cpd_p_yes(model, "quality_failure", **ev)  # noqa: E731
    assert q(quality_audit="pass", capacity_util="normal") < q(quality_audit="fail", capacity_util="high")


def test_mitigations_reduce_risk(fitted):
    model, _ = fitted
    assert bn.p_yes(model, "late_short_delivery", {"dual_sourced": "yes"}) < bn.p_yes(
        model, "late_short_delivery", {"dual_sourced": "no"}
    )
    assert bn.p_yes(model, "downstream_stockout", {"visibility": "yes"}) < bn.p_yes(
        model, "downstream_stockout", {"visibility": "no"}
    )


def test_diagnosis_ranks_disruption_above_drivers(fitted):
    model, _ = fitted
    diag = bn.diagnose(model).set_index("variable")
    assert diag.loc["supply_disruption", "lift"] > diag.loc["geopolitical_risk", "lift"].max()


def test_handoff_shapes_and_ranges(handoff):
    p_dis, p_q, summary = handoff
    assert list(p_dis.index) == net.SUPPLIERS and p_dis.shape[1] == 52
    assert ((p_dis.to_numpy() >= 0) & (p_dis.to_numpy() <= 1)).all()
    assert ((p_q.to_numpy() >= 0) & (p_q.to_numpy() <= 1)).all()
    assert set(summary["supplier_id"]) == set(net.SUPPLIERS)


def test_geopolitical_shock_raises_disruption_probability(fitted, supplier_weekly, handoff):
    model, _ = fitted
    p_dis, _, _ = handoff
    shocked, _, _ = bn.handoff(
        model, supplier_weekly, net.HORIZON_START, overrides={"SUP_API_A": {"geopolitical_risk": "high"}}
    )
    assert shocked.loc["SUP_API_A"].mean() > p_dis.loc["SUP_API_A"].mean()
    np.testing.assert_allclose(shocked.loc["SUP_EXC"], p_dis.loc["SUP_EXC"])


def test_markov_forecast_rows_are_distributions(supplier_weekly):
    f = bn.driver_forecast(supplier_weekly, "SUP_INT", "geopolitical_risk", 52)
    np.testing.assert_allclose(f.sum(axis=1), 1)
