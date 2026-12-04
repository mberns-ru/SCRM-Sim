"""Cached data loading and model runs shared by the dashboard pages.

Every cache is keyed on the data files' modification times, so a running app picks up new data as
soon as `python data/generate_data.py` rewrites the CSVs, without a restart or a manual cache clear.
Fitted models and simulation results use st.cache_resource: they are large and read-only, so the
pages share one copy instead of unpickling a new one on every rerun.
"""

import json

import pandas as pd
import streamlit as st

from risk import bayes_net as bn
from risk import data
from risk import monte_carlo as mc
from risk import network as net
from risk import simulator as sim

# Human-readable names for the suppliers, used in charts and tables.
SUPPLIER_NAMES = {n[0]: f"{n[0]} ({n[3]})" for n in net.NODES if n[2] == "supplier"}

GROUND_TRUTH_FILE = net.DATA_DIR / "ground_truth.json"


def _mtimes(paths) -> tuple:
    return tuple(p.stat().st_mtime_ns if p.exists() else None for p in paths)


def data_version() -> tuple:
    return _mtimes([*(net.DATA_DIR / f"{name}.csv" for name in data.TABLE_NAMES), GROUND_TRUTH_FILE])


@st.cache_data
def _load_tables(version: tuple) -> dict[str, pd.DataFrame]:
    return data.load_tables()


def load_tables() -> dict[str, pd.DataFrame]:
    return _load_tables(data_version())


@st.cache_data
def _load_ground_truth(version: tuple) -> dict:
    with open(GROUND_TRUTH_FILE, encoding="utf-8") as f:
        return json.load(f)


def load_ground_truth() -> dict:
    return _load_ground_truth(data_version())


# --- Bayesian network ------------------------------------------------------------------
@st.cache_resource(show_spinner="Fitting the Bayesian network...")
def _fitted_bn(version: tuple):
    return bn.fit(load_tables()["supplier_weekly"])


def fitted_bn():
    """(model, noisy-OR parameters) fitted to all five years of history."""
    return _fitted_bn(data_version())


@st.cache_data(show_spinner=False)
def _handoff(version: tuple, overrides: tuple):
    model, _ = fitted_bn()
    ov = {}
    for sup, driver, state in overrides:
        ov.setdefault(sup, {})[driver] = state
    return bn.handoff(model, load_tables()["supplier_weekly"], net.HORIZON_START, overrides=ov)


def handoff(overrides: dict | None = None):
    """Weekly P(disruption) and P(lot rejected) per supplier for the next 52 weeks.
    `overrides` maps supplier -> {driver: state} held for the whole year."""
    key = tuple(sorted((s, d, v) for s, drivers in (overrides or {}).items() for d, v in drivers.items()))
    return _handoff(data_version(), key)


@st.cache_data(show_spinner="Scoring the held-out year...")
def _holdout(version: tuple):
    return bn.holdout_forecast(load_tables()["supplier_weekly"])


def holdout():
    return _holdout(data_version())


# --- Monte Carlo -------------------------------------------------------------------------
def mc_inputs(overrides: dict | None = None):
    p_dis, p_q, summary = handoff(overrides)
    return mc.build_inputs(load_tables(), p_dis, p_q, summary)


@st.cache_resource(show_spinner="Simulating 52 weeks for every scenario...", max_entries=8)
def _run_monte_carlo(version: tuple, shocked: tuple, n_runs: int):
    inputs = mc_inputs({s: {"geopolitical_risk": "high"} for s in shocked})
    results, summary = mc.run_scenarios(inputs, n_runs=n_runs)
    return results, summary, inputs


def run_monte_carlo(shocked: tuple = (), n_runs: int = 5000):
    """Every mitigation scenario, with geopolitical risk held high all year for `shocked` suppliers."""
    return _run_monte_carlo(data_version(), tuple(sorted(shocked)), n_runs)


@st.cache_data(show_spinner="Sweeping safety stock from 2 to 8 weeks...")
def _safety_stock_sweep(version: tuple):
    return mc.safety_stock_sweep(mc_inputs())


def safety_stock_sweep():
    return _safety_stock_sweep(data_version())


@st.cache_resource(show_spinner="Running the stress test...", max_entries=16)
def _stress_test(version: tuple, scenario_name: str, supplier: str, weeks: int):
    scenario = next(s for s in mc.SCENARIOS if s.name == scenario_name)
    return mc.stress_test(mc_inputs(), scenario, supplier=supplier, weeks=weeks)


def stress_test(scenario_name: str = "Baseline", supplier: str = mc.STRESS_SUPPLIER, weeks: int = mc.STRESS_WEEKS):
    return _stress_test(data_version(), scenario_name, supplier, weeks)


# --- Scenario simulator ------------------------------------------------------------------------
SIM_RUNS = sim.SIM_RUNS


@st.cache_resource(show_spinner="Simulating the year...", max_entries=128)
def _simulate_plan(version: tuple, overrides: tuple, outages: tuple, applied: tuple, n_runs: int):
    threat = sim.Threat("plan", "plan", "", overrides=overrides, outages=outages)
    result = mc.simulate(mc_inputs(threat.override_dict()), sim.plan_scenario(threat, applied), n_runs)
    return result, mc.summarize(result)


def simulate_plan(threat: sim.Threat, applied=(), n_runs: int = SIM_RUNS):
    """Monte Carlo result and summary for a threat (preselected or custom) with a set of mitigations
    applied. Cached on what the threat does, not its name; the order of `applied` does not matter, and
    every plan uses the same seed (common random numbers)."""
    return _simulate_plan(data_version(), tuple(sorted(threat.overrides)), tuple(threat.outages),
                          tuple(sorted(applied)), n_runs)


def evaluate_plan(threat: sim.Threat, applied=()):
    """A plan's result and summary, and the recommendation for its next step."""
    applied = list(applied)
    result, summary = simulate_plan(threat, applied)
    candidates = {m: simulate_plan(threat, [*applied, m])[1] for m in sim.MITIGATIONS if m not in applied}
    return result, summary, sim.recommend(summary, candidates)


def recommended_path(threat: sim.Threat) -> list[str]:
    """Mitigations in the order the simulator recommends them for a threat, until none pays off."""
    return sim.recommended_path(lambda applied: simulate_plan(threat, applied)[1])


@st.cache_data(show_spinner="Running the validation checks...")
def _mc_validation(version: tuple):
    return mc.validate(mc_inputs(), load_ground_truth())


def mc_validation():
    return _mc_validation(data_version())
