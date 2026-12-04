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


def test_demand_fit_close_to_truth(mc_inputs, ground_truth):
    d = mc_inputs.demand
    truth = ground_truth["demand"]
    t = d["future_weeks"]
    true_mean = (
        truth["base_per_week"]
        * (1 + truth["trend_per_year"]) ** (t / 52)
        * (1 + truth["season_amplitude"] * np.sin(2 * np.pi * t / 52))
    )
    assert np.abs(d["mean"] / true_mean - 1).max() < 0.05


def test_visibility_shortens_disruptions(mc_inputs):
    assert mc_inputs.durations["vis_mult"] < 1


def test_no_disruptions_means_full_service(mc_inputs):
    clean = dataclasses.replace(mc_inputs, p_quality=mc_inputs.p_quality * 0)
    s = mc.summarize(mc.simulate(clean, mc.Scenario("none", disruption_mult=0), N_RUNS))
    assert s["fill_rate_mean"] > 0.999
    assert s["p_any_stockout"] < 0.01


def test_weeks_of_cover_is_stable_without_disruptions(mc_inputs):
    r = mc.simulate(mc_inputs, mc.Scenario("none", disruption_mult=0), N_RUNS)
    cover = r["weeks_of_cover"].mean(axis=0)
    assert cover[-1] > 0.8 * cover[0]


def test_mitigations_improve_service(mc_inputs):
    _, summary = mc.run_scenarios(mc_inputs, n_runs=N_RUNS)
    s = summary.set_index("scenario")["fill_rate_mean"]
    for name in ["Dual-source intermediate", "+4 weeks safety stock", "Visibility for all suppliers"]:
        assert s[name] > s["Baseline"], name


def test_more_disruption_means_worse_service(mc_inputs):
    low = mc.summarize(mc.simulate(mc_inputs, mc.Scenario("low", disruption_mult=0.5), N_RUNS))
    high = mc.summarize(mc.simulate(mc_inputs, mc.Scenario("high", disruption_mult=2.0), N_RUNS))
    assert high["fill_rate_mean"] < low["fill_rate_mean"]
    assert high["revenue_at_risk_var95"] > low["revenue_at_risk_var95"]


def test_results_are_reproducible(mc_inputs):
    a = mc.simulate(mc_inputs, n_runs=200, seed=7)
    b = mc.simulate(mc_inputs, n_runs=200, seed=7)
    np.testing.assert_array_equal(a["units_short"], b["units_short"])


def test_metrics_are_consistent(mc_inputs):
    r = mc.simulate(mc_inputs, n_runs=N_RUNS)
    s = mc.summarize(r)
    assert 0 <= s["fill_rate_p5"] <= s["fill_rate_mean"] <= 1
    assert s["revenue_at_risk_var95"] <= s["revenue_at_risk_cvar95"]
    np.testing.assert_allclose(r["patient_weeks_lost"], r["units_short"] * net.PATIENT_WEEKS_PER_PACK)
