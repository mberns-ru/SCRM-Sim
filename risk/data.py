"""Load the synthetic CSVs in data/ as DataFrames."""

import pandas as pd

from risk import external as ext
from risk import network as net

TABLE_NAMES = [
    "supplier_weekly",
    "disruption_events",
    "shipments",
    "demand_weekly",
    "nodes",
    "lanes",
    "inventory_policy",
]


def load_tables(data_dir=net.DATA_DIR) -> dict[str, pd.DataFrame]:
    return {name: pd.read_csv(data_dir / f"{name}.csv") for name in TABLE_NAMES}


# Plain-language description of each table and its columns: the Data page's file catalog and the
# technical reference (docs/reference) both read these.
TABLE_SUMMARIES = {
    "supplier_weekly": "Weekly risk drivers and outcomes for each supplier.",
    "disruption_events": "Every disruption episode: supplier, start, length and cause.",
    "shipments": "Every shipment, with its lead time and quality result.",
    "demand_weekly": "Weekly patient demand at each distribution center.",
    "nodes": "The suppliers, manufacturing sites and distribution centers.",
    "lanes": "The links between nodes and their planned lead times.",
    "inventory_policy": "Safety stock and starting inventory for each buffer.",
}

# Full description and column dictionary per file.
TABLE_DOCS = {
    "supplier_weekly": (
        "Weekly risk monitoring, one row per supplier-week: the risk drivers and what happened that week.",
        {
            "week / week_start": "Week index (0 = first week of 2021) and its Monday.",
            "supplier_id, region": "Supplier and the region it sits in.",
            "geopolitical_risk": "low / medium / high. Real data: the Caldara & Iacoviello country GPR index for "
            "the supplier's country, log z-scored against 1985-2019 (z < 1 low, 1-2 medium, >= 2 high).",
            "natural_hazard": "yes / no. Real data: a GDACS Orange/Red earthquake, cyclone, flood, volcano or "
            "wildfire alert was active near the supplier's city that week.",
            "regulatory_risk": "low / medium / high. Real data: how many firms in the supplier's country FDA "
            f"added to Import Alert 66-40 (drug GMP failures) in the {ext.FDA_WINDOW_DAYS} days before the week "
            f"(under {ext.FDA_COUNT_CUTOFFS[0]} low, {ext.FDA_COUNT_CUTOFFS[0]}-{ext.FDA_COUNT_CUTOFFS[1] - 1} medium, "
            f"{ext.FDA_COUNT_CUTOFFS[1]}+ high). Import alerts target foreign firms, so the US supplier stays low.",
            "financial_stress": "yes / no. Supplier financial-health watch flag.",
            "quality_audit": "pass / marginal / fail. Most recent quarterly audit result.",
            "capacity_util": "normal / high. The supplier is running near its capacity.",
            "dual_sourced": "yes / no. The material has a second qualified source (flexibility).",
            "visibility": "yes / no. The supplier shares inventory and forecast data (visibility program).",
            "supply_disruption": "yes / no. A disruption started this week.",
            "quality_failure": "yes / no. A lot from this supplier was rejected this week.",
            "late_short_delivery": "yes / no. This week's delivery was late or short.",
            "downstream_stockout": "yes / no. The receiving site ran short of this material.",
        },
    ),
    "disruption_events": (
        "One row per supplier disruption episode. Used to fit how long disruptions last.",
        {
            "event_id, node_id": "Event and supplier.",
            "start_week, start_date": "When the disruption began.",
            "duration_wk": "How many weeks the supplier could not ship.",
            "cause, cause_category": "Trigger and its risk category (Wang & Jie, 2019).",
            "visibility": "Whether the supplier was in the visibility program at the time.",
            "units_lost": "Approximate packs of supply lost (duration × typical weekly volume).",
        },
    ),
    "shipments": (
        "Every shipment on every lane. Used to fit normal lead times and to measure on-time-in-full.",
        {
            "shipment_id, from_node, to_node, mode": "Shipment and lane.",
            "ship_week, ship_date": "When it left.",
            "qty": "Packs-equivalent shipped.",
            "planned_lt_wk, actual_lt_wk": "Planned and actual lead time in weeks.",
            "rejected_qty": "Quantity rejected at receipt (quality failure).",
            "on_time_in_full": "False if the shipment was late, short or rejected.",
        },
    ),
    "demand_weekly": (
        "Weekly patient demand at each distribution center (packs).",
        {"week, week_start": "Week.", "dc_id": "Distribution center.", "demand_units": "Packs demanded."},
    ),
    "nodes": (
        "Every supplier, site and distribution center in the network.",
        {
            "node_id, role, tier, region": "Identity and location.",
            "weekly_capacity": "Packs per week it can supply or make.",
            "single_source": "The only source of its material.",
            "active_baseline": "Supplies Product X today (the backup supplier does not).",
        },
    ),
    "lanes": (
        "Links between nodes with their planned lead times.",
        {
            "from_node, to_node, mode": "Lane and transport mode.",
            "lead_time_mean_wk, lead_time_sd_wk": "Planned lead time (weeks).",
        },
    ),
    "inventory_policy": (
        "Safety stock and starting inventory for each buffer in the network.",
        {
            "node_id, buffer": "Node that fills the buffer and the material held.",
            "safety_stock_wk": "Safety stock, weeks of demand.",
            "review_period_wk": "How often orders are placed.",
            "starting_inventory": "On-hand at the start of the forecast year.",
            "unit_value_usd": "Value of one pack-equivalent at this stage.",
        },
    ),
}
