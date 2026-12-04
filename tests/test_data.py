import importlib.util

import pandas as pd

from risk import network as net

GENERATOR = net.DATA_DIR / "generate_data.py"


def load_generator():
    spec = importlib.util.spec_from_file_location("generate_data", GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generator_is_deterministic_and_matches_committed_data(tmp_path):
    load_generator().generate(out_dir=tmp_path)
    for path in sorted(tmp_path.iterdir()):
        assert path.read_bytes() == (net.DATA_DIR / path.name).read_bytes(), path.name


def test_row_counts(tables, supplier_weekly):
    assert len(supplier_weekly) == len(net.SUPPLIERS) * net.N_WEEKS
    assert len(tables["demand_weekly"]) == len(net.DCS) * net.N_WEEKS
    assert len(tables["nodes"]) == len(net.NODES)
    assert len(tables["lanes"]) == len(net.LANES)


def test_bn_columns_use_declared_states(supplier_weekly):
    for var, states in net.BN_STATES.items():
        assert set(supplier_weekly[var].unique()) <= set(states), var


def test_events_do_not_overlap(tables):
    ev = tables["disruption_events"].sort_values(["node_id", "start_week"])
    for _, g in ev.groupby("node_id"):
        ends = (g["start_week"] + g["duration_wk"]).to_numpy()
        assert (g["start_week"].to_numpy()[1:] >= ends[:-1]).all()


def test_shipments_reference_known_lanes(tables):
    lanes = set(map(tuple, tables["lanes"][["from_node", "to_node"]].to_numpy()))
    ships = set(map(tuple, tables["shipments"][["from_node", "to_node"]].to_numpy()))
    assert ships <= lanes
    rejected = tables["shipments"]["rejected_qty"]
    assert (rejected >= 0).all() and (rejected <= tables["shipments"]["qty"]).all()


def test_demand_is_positive(tables):
    d = tables["demand_weekly"]
    assert (d["demand_units"] > 0).all()
    weekly = d.groupby("week")["demand_units"].sum()
    assert 900 < weekly.head(52).mean() < 1100  # ~1,000 packs/week in year one
    assert isinstance(weekly, pd.Series)
