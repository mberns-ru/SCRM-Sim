"""Scenario simulator: plans, the recommendation rule and the weekly map data."""

import numpy as np
import pytest

from risk import monte_carlo as mc
from risk import network as net
from risk import simulator as sim

RUNS = 2000


def _summary(revenue, inventory, **extra):
    return {"revenue_at_risk_mean": revenue, "inventory_value_mean": inventory, "fill_rate_mean": 0.95,
            "p_any_stockout": 0.5, "patient_weeks_lost_mean": 100.0, "revenue_at_risk_cvar95": 2 * revenue, **extra}


def _run(mc_inputs, threat_key, applied=()):
    result = mc.simulate(mc_inputs, sim.plan_scenario(sim.THREAT_BY_KEY[threat_key], applied), RUNS)
    return result, mc.summarize(result)


def _recommend(mc_inputs, threat_key, applied=()):
    current = _run(mc_inputs, threat_key, applied)[1]
    candidates = {m: _run(mc_inputs, threat_key, [*applied, m])[1] for m in sim.MITIGATIONS if m not in applied}
    return sim.recommend(current, candidates)


def test_plan_scenario_combines_mitigations():
    threat = sim.THREAT_BY_KEY["shanghai_lockdown"]
    s = sim.plan_scenario(threat, ["Dual-source intermediate", "+4 weeks safety stock"])
    assert s.backup_share == 0.3 and s.extra_fg_ss_wk == 4.0 and not s.visibility_all
    assert s.outages == threat.outages
    assert sim.plan_scenario(threat).name == "No mitigation"


def test_every_threat_names_real_suppliers_and_states():
    for t in sim.THREATS:
        for sup, driver, state in t.overrides:
            assert sup in net.SUPPLIERS and state in net.BN_STATES[driver]
        for node, start, weeks in t.outages:
            assert node in net.SUPPLIERS and 0 <= start and start + weeks <= 52


def test_recommend_picks_largest_saving():
    current = _summary(5e6, 10e6)  # expected cost 5 + 2 = 7M
    rec = sim.recommend(current, {"a": _summary(4e6, 10e6), "b": _summary(1e6, 14e6)})  # 6M, 3.8M
    assert rec.name == "b"
    assert list(rec.options["mitigation"]) == ["b", "a"]
    assert rec.options.loc[0, "saving"] == pytest.approx(3.2e6)


def test_recommend_none_below_thresholds():
    current = _summary(5e6, 10e6)
    assert sim.recommend(current, {"a": _summary(4.95e6, 10e6)}).name is None  # saves 50k < 100k
    assert sim.recommend(current, {"a": _summary(4.8e6, 10e6)}).name is None  # 200k < 5% of 7M
    assert sim.recommend(current, {"a": _summary(1e6, 40e6)}).name is None  # stock costs more than it saves
    assert sim.recommend(current, {}).name is None


def test_node_trouble_shape_and_range(mc_inputs):
    result, _ = _run(mc_inputs, "expected")
    t = sim.node_trouble(result)
    assert t.shape == (52, len(net.NODES))
    assert set(t.columns) == {n[0] for n in net.NODES}
    assert ((t >= 0) & (t <= 1)).all().all()
    assert 0 <= sim.worst_week(result) < 52


def test_forced_outage_is_down_in_every_run(mc_inputs):
    result, _ = _run(mc_inputs, "shanghai_lockdown")
    (sup, start, weeks), = sim.THREAT_BY_KEY["shanghai_lockdown"].outages
    assert np.allclose(result["p_down"][sup].iloc[start:start + weeks], 1.0)
    # The trouble travels downstream: the API site's intermediate buffer runs low during the outage.
    t = sim.node_trouble(result)
    assert t["MFG_API"].iloc[start:start + weeks].max() > t["MFG_API"].iloc[:start].max()


def test_dual_sourcing_recommended_for_the_lockdown(mc_inputs):
    assert _recommend(mc_inputs, "shanghai_lockdown").name == "Dual-source intermediate"


def test_safety_stock_recommended_for_the_excipient_failure(mc_inputs):
    # Dual sourcing the intermediate does nothing for an excipient outage; finished-goods stock does.
    assert _recommend(mc_inputs, "excipient_failure").name == "+4 weeks safety stock"


def test_recommendations_stop(mc_inputs):
    applied: list[str] = []
    for _ in range(len(sim.MITIGATIONS) + 1):
        rec = _recommend(mc_inputs, "expected", applied)
        if rec.name is None:
            break
        applied.append(rec.name)
    assert rec.name is None and len(applied) < len(sim.MITIGATIONS)


def test_custom_threat_from_controls():
    t = sim.custom_threat({"SUP_INT": {"geopolitical_risk": "high"}}, [("MFG_DP", 10, 4)])
    assert t.key == sim.CUSTOM_KEY
    assert t.override_dict() == {"SUP_INT": {"geopolitical_risk": "high"}}
    assert "SUP_INT" in t.description and "MFG_DP down weeks 11–14" in t.description
    assert "follows its forecast" in sim.custom_threat().description


def test_site_outage_stops_production_downstream(mc_inputs):
    threat = sim.custom_threat(outages=[("MFG_DP", 10, 6)])
    result = mc.simulate(mc_inputs, sim.plan_scenario(threat), RUNS)
    base = mc.simulate(mc_inputs, sim.plan_scenario(sim.custom_threat()), RUNS)
    t = sim.node_trouble(result)
    assert np.allclose(t["MFG_DP"].iloc[10:16], 1.0)
    assert result["units_short"].mean() > base["units_short"].mean()
