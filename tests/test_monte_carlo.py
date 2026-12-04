"""Tests for the Monte Carlo simulation (risk/monte_carlo.py)."""

import dataclasses

import numpy as np
import pytest

from risk import monte_carlo as mc
from risk import network as net

N_RUNS = 1000


def test_lead_time_fit_matches_truth(mc_inputs, ground_truth):
    lt = mc_inputs.lead_time
    for lane, truth in ground_truth["lead_time_wk"].items():
        src = lane.split("->")[0]
        fitted_mean = np.exp(lt.loc[src, "mu"] + lt.loc[src, "sigma"] ** 2 / 2)
        assert fitted_mean == pytest.approx(truth["mean"], rel=0.1), lane


def test_validation_checks_all_pass(mc_inputs, ground_truth):
    checks = mc.validate(mc_inputs, ground_truth, n_runs=N_RUNS)
    assert checks["passed"].all(), checks[~checks["passed"]]


def test_visibility_shortens_disruptions(mc_inputs):
    assert mc_inputs.durations["vis_mult"] < 1


def test_mitigations_improve_service(mc_inputs):
    _, summary = mc.run_scenarios(mc_inputs, n_runs=N_RUNS)
    s = summary.set_index("scenario")["fill_rate_mean"]
    for name in ["Dual-source intermediate", "+4 weeks safety stock", "Visibility for all suppliers"]:
        assert s[name] > s["Baseline"], name


def test_more_safety_stock_means_less_risk_and_more_inventory(mc_inputs):
    sweep = mc.safety_stock_sweep(mc_inputs, levels=[2, 5, 8], n_runs=500)
    assert sweep["fill_rate_mean"].is_monotonic_increasing
    assert sweep["inventory_value_mean"].is_monotonic_increasing
    assert sweep["revenue_at_risk_mean"].is_monotonic_decreasing


def test_backup_ramp():
    assert mc.backup_ramp(np.array([0, mc.BACKUP_START_WK]))[1] == 0
    assert mc.backup_ramp(np.array([mc.BACKUP_START_WK + mc.BACKUP_RAMP_WK]))[0] == 1
    mid = mc.backup_ramp(np.array([mc.BACKUP_START_WK + mc.BACKUP_RAMP_WK / 2]))[0]
    assert 0 < mid < 1


def test_backorders_split_short_into_late_and_lost(mc_inputs):
    r = mc.simulate(mc_inputs, n_runs=N_RUNS)
    np.testing.assert_allclose(r["units_late"] + r["units_lost"], r["units_short"])
    assert (r["units_late"] >= -1e-9).all()
    np.testing.assert_allclose(r["patient_weeks_lost"], r["units_lost"] * net.PATIENT_WEEKS_PER_PACK)
    np.testing.assert_allclose(r["revenue_lost"], r["units_lost"] * net.PACK_PRICE_USD)


def test_stress_test_isolated_outage_absorbed_long_one_not(mc_inputs):
    """With no other risk, a 6-week outage is absorbed by the buffers; a 20-week one is not."""
    quiet = dataclasses.replace(mc_inputs, p_disruption=mc_inputs.p_disruption * 0, p_quality=mc_inputs.p_quality * 0)
    assert mc.stress_test(quiet, weeks=6, n_runs=200)["p_shortage"] == 0
    long = mc.stress_test(quiet, weeks=20, n_runs=200)
    assert long["p_shortage"] > 0.9 and long["time_to_impact_wk"] > 0


def test_dual_sourcing_protects_against_the_outage(mc_inputs):
    base = mc.stress_test(mc_inputs, mc.SCENARIOS[0], weeks=12, n_runs=500)
    dual = mc.stress_test(mc_inputs, mc.SCENARIOS[1], weeks=12, n_runs=500)
    assert dual["extra_units_lost_mean"] < base["extra_units_lost_mean"]


def test_common_random_numbers_pair_the_runs(mc_inputs):
    """A forced outage at a supplier that is never used must not change anything."""
    unused = mc.simulate(mc_inputs, mc.stress_scenario("SUP_INT_B", 4, 6), n_runs=200, seed=3)
    ref = mc.simulate(mc_inputs, mc.SCENARIOS[0], n_runs=200, seed=3)
    np.testing.assert_array_equal(unused["short"], ref["short"])


def test_results_are_reproducible(mc_inputs):
    a = mc.simulate(mc_inputs, n_runs=200, seed=7)
    b = mc.simulate(mc_inputs, n_runs=200, seed=7)
    np.testing.assert_array_equal(a["units_short"], b["units_short"])


def test_metrics_are_consistent(mc_inputs):
    r = mc.simulate(mc_inputs, n_runs=N_RUNS)
    s = mc.summarize(r)
    assert 0 <= s["fill_rate_p5"] <= s["fill_rate_mean"] <= 1
    assert s["revenue_at_risk_var95"] <= s["revenue_at_risk_cvar95"]
    assert 0 <= s["weeks_below_95"] <= s["weeks_below_99"] <= 1
    assert (r["min_weekly_fill"] <= r["fill_rate"] + 1e-12).all()
