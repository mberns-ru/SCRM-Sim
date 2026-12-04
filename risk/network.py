"""Fictional single-product supply network shared by the data generator and the models.

Everything is counted in finished-pack equivalents (1 unit of each input makes 1 pack),
so material flows can be compared directly across tiers.
"""

from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

PRODUCT = "Product X"
START_DATE = "2021-01-04"  # first Monday of 2021
N_WEEKS = 260  # 5 years of weekly history
# The forecast year starts the week after history ends.
HORIZON_START = (date.fromisoformat(START_DATE) + timedelta(weeks=N_WEEKS)).isoformat()
SEED = 20261202

# Weeks of therapy in one pack, used to express shortages in patient terms.
PATIENT_WEEKS_PER_PACK = 4

# --- Nodes --------------------------------------------------------------------
# weekly_capacity is in packs/week; mean total demand is ~1,000 packs/week.
NODES = [
    # node_id,      role,                              tier,           region,    capacity, single_source, active_baseline
    ("SUP_API_A", "API starting-material supplier", "supplier", "India", 1600, True, True),
    ("SUP_INT", "Key intermediate supplier", "supplier", "China", 1600, True, True),
    ("SUP_EXC", "Excipient supplier", "supplier", "EU", 1800, False, True),
    ("SUP_PKG", "Packaging components supplier", "supplier", "US", 1800, False, True),
    ("SUP_INT_B", "Backup key-intermediate supplier", "supplier", "EU", 800, False, False),
    ("MFG_API", "API manufacturing site", "manufacturing", "Ireland", 1400, False, True),
    ("MFG_DP", "Drug product (formulation) site", "manufacturing", "US", 1400, False, True),
    ("MFG_PKG", "Packaging site", "manufacturing", "US", 1500, False, True),
    ("DC_USE", "Distribution center, US East", "distribution", "US", None, False, True),
    ("DC_USW", "Distribution center, US West", "distribution", "US", None, False, True),
    ("DC_EU", "Distribution center, EU", "distribution", "EU", None, False, True),
]
NODE_COLUMNS = ["node_id", "role", "tier", "region", "weekly_capacity", "single_source", "active_baseline"]

SUPPLIERS = [n[0] for n in NODES if n[2] == "supplier"]
DCS = [n[0] for n in NODES if n[2] == "distribution"]

# Material supplied by each supplier, and the site that consumes it.
SUPPLIER_MATERIAL = {
    "SUP_API_A": "api_sm",
    "SUP_INT_B": "intermediate",
    "SUP_INT": "intermediate",
    "SUP_EXC": "excipient",
    "SUP_PKG": "packaging",
}

# --- Lanes --------------------------------------------------------------------
# Lead times are lognormal in weeks; mean and sd are the true (generator) values.
LANES = [
    # from,       to,        mode,    lt_mean, lt_sd
    ("SUP_API_A", "MFG_API", "ocean", 6.0, 1.5),
    ("SUP_INT_B", "MFG_API", "road", 2.0, 0.5),
    ("SUP_INT", "MFG_API", "ocean", 7.0, 1.8),
    ("SUP_EXC", "MFG_DP", "road", 2.0, 0.5),
    ("SUP_PKG", "MFG_PKG", "road", 1.5, 0.4),
    ("MFG_API", "MFG_DP", "air", 1.0, 0.2),
    ("MFG_DP", "MFG_PKG", "road", 1.0, 0.2),
    ("MFG_PKG", "DC_USE", "road", 1.0, 0.2),
    ("MFG_PKG", "DC_USW", "road", 1.0, 0.2),
    ("MFG_PKG", "DC_EU", "air", 1.0, 0.3),
]
LANE_COLUMNS = ["from_node", "to_node", "mode", "lead_time_mean_wk", "lead_time_sd_wk"]

# --- Map locations --------------------------------------------------------------
# Illustrative only: each fictional node is placed in a plausible city for its region so
# the network can be drawn on a map. Not real sites; not part of the generated data.
NODE_LOCATIONS = {
    # node_id:     (place,                   lat,     lon)
    "SUP_API_A": ("Hyderabad, India", 17.39, 78.49),
    "SUP_INT": ("Shanghai, China", 31.23, 121.47),
    "SUP_EXC": ("Kraków, Poland", 50.06, 19.94),
    "SUP_INT_B": ("Milan, Italy", 45.46, 9.19),
    "SUP_PKG": ("Chicago, US", 41.88, -87.63),
    "MFG_API": ("Cork, Ireland", 51.90, -8.47),
    "MFG_DP": ("Raleigh, US", 35.78, -78.64),
    "MFG_PKG": ("Dallas, US", 32.78, -96.80),
    "DC_USE": ("Boston, US", 42.36, -71.06),
    "DC_USW": ("Reno, US", 39.53, -119.81),
    "DC_EU": ("Amsterdam, Netherlands", 52.37, 4.90),
}

# --- Demand -------------------------------------------------------------------
DC_DEMAND_SHARE = {"DC_USE": 0.45, "DC_USW": 0.30, "DC_EU": 0.25}
DEMAND_BASE = 1000.0  # packs/week, total, at week 0
DEMAND_TREND = 0.03  # +3% per year
DEMAND_SEASON_AMP = 0.08  # +/-8% annual cycle
DEMAND_CV = 0.08  # week-to-week noise
DEMAND_SPIKE_P = 0.015  # chance a week has a demand spike
DEMAND_SPIKE_MULT = 1.5

# --- Inventory policy -----------------------------------------------------------
# Safety stock in weeks of mean demand, held at the buffer that node feeds.
INVENTORY_POLICY = [
    # node_id,     material buffer, safety_stock_wk, review_period_wk, unit_value_usd
    ("SUP_API_A", "api_sm", 2, 1, 150),
    ("SUP_INT", "intermediate", 2, 1, 120),
    ("SUP_EXC", "excipient", 2, 1, 15),
    ("SUP_PKG", "packaging", 2, 1, 10),
    ("MFG_API", "api", 3, 1, 600),
    ("MFG_DP", "drug_product", 2, 1, 900),
    ("MFG_PKG", "finished_goods", 4, 1, 2500),
]

# Manufacturing: inputs consumed 1:1, fixed production time in weeks.
SITES = {
    "MFG_API": {"inputs": ["api_sm", "intermediate"], "output": "api", "prod_time": 2},
    "MFG_DP": {"inputs": ["api", "excipient"], "output": "drug_product", "prod_time": 2},
    "MFG_PKG": {"inputs": ["drug_product", "packaging"], "output": "finished_goods", "prod_time": 1},
}

# Selling price per pack, used for revenue at risk.
PACK_PRICE_USD = 2500

# --- Bayesian network ---------------------------------------------------------
# Variable states, in the order used everywhere (CSV values and CPT columns).
BN_STATES = {
    "geopolitical_risk": ["low", "medium", "high"],
    "natural_hazard": ["no", "yes"],
    "regulatory_risk": ["low", "medium", "high"],
    "financial_stress": ["no", "yes"],
    "quality_audit": ["pass", "marginal", "fail"],
    "capacity_util": ["normal", "high"],
    "dual_sourced": ["no", "yes"],
    "visibility": ["no", "yes"],
    "supply_disruption": ["no", "yes"],
    "quality_failure": ["no", "yes"],
    "late_short_delivery": ["no", "yes"],
    "downstream_stockout": ["no", "yes"],
}

BN_EDGES = [
    ("geopolitical_risk", "supply_disruption"),
    ("natural_hazard", "supply_disruption"),
    ("financial_stress", "supply_disruption"),
    ("regulatory_risk", "supply_disruption"),
    ("quality_audit", "quality_failure"),
    ("capacity_util", "quality_failure"),
    ("regulatory_risk", "quality_failure"),
    ("supply_disruption", "late_short_delivery"),
    ("quality_failure", "late_short_delivery"),
    ("dual_sourced", "late_short_delivery"),
    ("late_short_delivery", "downstream_stockout"),
    ("visibility", "downstream_stockout"),
]

# Wang & Jie (2019) category of each BN variable, used for labels and colors.
BN_CATEGORY = {
    "geopolitical_risk": "External: environmental",
    "natural_hazard": "External: environmental",
    "regulatory_risk": "External: environmental",
    "financial_stress": "Internal: financial",
    "quality_audit": "Internal: quality",
    "capacity_util": "Internal: operations",
    "dual_sourced": "Mitigation: flexibility",
    "visibility": "Mitigation: visibility",
    "supply_disruption": "External: supply",
    "quality_failure": "Internal: quality",
    "late_short_delivery": "External: supply",
    "downstream_stockout": "Outcome",
}

# Each Bayesian-network risk driver in the two literature taxonomies (Methods page and the reference):
# driver -> (data source, Jaberidoost et al. 2013 category, Wang & Jie 2019 category).
RISK_TAXONOMY = {
    "geopolitical_risk": ("Real (GPR index)", "Political", "External: environmental"),
    "natural_hazard": ("Real (GDACS alerts)", "Environmental", "External: environmental"),
    "regulatory_risk": ("Real (FDA Import Alert 66-40)", "Regulatory", "External: environmental (legal)"),
    "financial_stress": ("Simulated", "Financial", "Internal: financial"),
    "quality_audit": ("Simulated", "Quality", "Internal: quality"),
    "capacity_util": ("Simulated", "Supply / organizational", "Internal: operations"),
}

BN_LABELS = {
    "geopolitical_risk": "Geopolitical risk",
    "natural_hazard": "Natural hazard",
    "regulatory_risk": "Regulatory risk (FDA)",
    "financial_stress": "Supplier financial stress",
    "quality_audit": "Quality audit result",
    "capacity_util": "Capacity utilization",
    "dual_sourced": "Dual sourced",
    "visibility": "Supply visibility",
    "supply_disruption": "Supply disruption starts",
    "quality_failure": "Quality failure (lot rejected)",
    "late_short_delivery": "Late or short delivery",
    "downstream_stockout": "Downstream material shortage",
}
