"""Per-supplier views of the history tables, for the supplier risk profile page."""

import pandas as pd

from risk import network as net

QUARTER_WEEKS = 13


def supplier_facts(nodes, lanes, supplier_weekly, sup):
    """Key facts about one supplier as an ordered {label: value} dict."""
    node = nodes.set_index("node_id").loc[sup]
    lane = lanes[lanes["from_node"] == sup].iloc[0]
    own = supplier_weekly[supplier_weekly["supplier_id"] == sup].sort_values("week")
    vis_weeks = own.loc[own["visibility"] == "yes", "week_start"]
    material = net.SUPPLIER_MATERIAL[sup].replace("_", " ")
    return {
        "Role": node["role"],
        "Material": material,
        "Region": node["region"],
        "Ships to": lane["to_node"],
        "Lane": f"{lane['mode']}, {lane['lead_time_mean_wk']:g} weeks planned",
        "Capacity": f"{int(node['weekly_capacity']):,} packs/week",
        "Single source today": "yes" if bool(node["single_source"]) else "no",
        "Material dual sourced": own["dual_sourced"].iloc[-1],
        "Used for Product X today": "yes" if bool(node["active_baseline"]) else "no (qualified backup)",
        "In visibility program": f"since {vis_weeks.iloc[0]}" if len(vis_weeks) else "no",
    }


def episodes(events, sup):
    """Disruption episodes for one supplier with start and end dates (for a timeline)."""
    ev = events[events["node_id"] == sup].copy()
    ev["start"] = pd.to_datetime(ev["start_date"])
    ev["end"] = ev["start"] + pd.to_timedelta(ev["duration_wk"] * 7, unit="D")
    ev["cause"] = ev["cause"].str.replace("_", " ")
    return ev[["event_id", "start", "end", "duration_wk", "cause", "cause_category", "visibility"]].reset_index(drop=True)


def episode_stats(events, sup):
    ev = events[events["node_id"] == sup]
    return {"count": len(ev), "median_wk": float(ev["duration_wk"].median()) if len(ev) else 0.0}


def audit_history(supplier_weekly, sup):
    """One row per quarter with that quarter's audit result."""
    own = supplier_weekly[supplier_weekly["supplier_id"] == sup].sort_values("week")
    q = own[own["week"] % QUARTER_WEEKS == 0]
    return pd.DataFrame(
        {"quarter_start": pd.to_datetime(q["week_start"]).to_numpy(), "audit": q["quality_audit"].to_numpy()}
    )


def rejections_by_quarter(shipments, sup):
    """Number of rejected lots per quarter, including quarters with none."""
    ships = shipments[shipments["from_node"] == sup]
    quarter = ships["ship_week"] // QUARTER_WEEKS
    rejected = (ships["rejected_qty"] > 0).groupby(quarter).sum()
    n_quarters = -(-net.N_WEEKS // QUARTER_WEEKS)
    rejected = rejected.reindex(range(n_quarters), fill_value=0)
    starts = pd.to_datetime(net.START_DATE) + pd.to_timedelta(rejected.index * QUARTER_WEEKS * 7, unit="D")
    return pd.DataFrame({"quarter_start": starts, "rejected_lots": rejected.to_numpy().astype(int)})


def otif(shipments, sup):
    """Share of the supplier's shipments that were on time and in full."""
    return float(shipments.loc[shipments["from_node"] == sup, "on_time_in_full"].mean())
