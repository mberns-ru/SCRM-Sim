"""Generate the supply-risk dataset for the dashboard.

Three Bayesian-network root nodes come from real public data, joined on each fictional
supplier's city or country (risk/network.py NODE_LOCATIONS):
- geopolitical_risk: Caldara & Iacoviello country GPR index (data/raw/gpr_monthly.csv)
- natural_hazard: GDACS Orange/Red alerts within a radius of the supplier (data/raw/gdacs_events.csv)
- regulatory_risk: the country's recent FDA Import Alert 66-40 listings (data/raw/fda_import_alert_66_40.csv)
The transforms are in risk/external.py. Every other driver, and everything downstream of the
drivers (disruptions, quality failures, deliveries, stockouts, shipments, demand), is sampled
from a known ground-truth model, so the Bayesian network and the Monte Carlo can be checked
against the true parameters. The supplier, site and product names are fictional.

This script reads only the caches in data/raw/ (no network) and is seeded and deterministic.
Run from the project root:
    python data/fetch_external.py   # only to refresh the caches
    python data/generate_data.py
"""

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from risk import external as ext  # noqa: E402
from risk import network as net  # noqa: E402

# --- Ground truth: synthetic risk-driver regimes -------------------------------------
# geopolitical_risk, natural_hazard and regulatory_risk are not sampled: they come from public
# data (see risk/external.py). The remaining drivers are synthetic.

# Financial stress: 2-state Markov chain per supplier (enter, exit probabilities).
FIN_CHAIN = {
    "SUP_API_A": (0.010, 0.05),
    "SUP_INT": (0.015, 0.04),
    "SUP_EXC": (0.005, 0.08),
    "SUP_PKG": (0.005, 0.08),
    "SUP_INT_B": (0.008, 0.06),
}

# Quality audit result, redrawn each quarter: P(pass, marginal, fail).
AUDIT_MIX = {
    "SUP_API_A": [0.70, 0.22, 0.08],
    "SUP_INT": [0.55, 0.30, 0.15],
    "SUP_EXC": [0.85, 0.12, 0.03],
    "SUP_PKG": [0.90, 0.08, 0.02],
    "SUP_INT_B": [0.80, 0.15, 0.05],
}

# High capacity utilization: 2-state Markov chain (enter, exit).
UTIL_CHAIN = (0.04, 0.15)

# Mitigations. dual_sourced is fixed per supplier. visibility comes from a data-sharing
# program rolled out over time (week it starts; None = never).
DUAL_SOURCED = {"SUP_API_A": False, "SUP_INT": False, "SUP_EXC": True, "SUP_PKG": True, "SUP_INT_B": True}
VISIBILITY_FROM = {"SUP_API_A": 130, "SUP_INT": None, "SUP_EXC": 0, "SUP_PKG": 0, "SUP_INT_B": 78}

# --- Ground truth: Bayesian network CPTs ------------------------------------------
# supply_disruption is a noisy-OR: each active driver can independently start a disruption.
DISRUPT_LEAK = 0.01
DISRUPT_GEO = {"low": 0.0, "medium": 0.015, "high": 0.06}
DISRUPT_HAZARD = 0.12
DISRUPT_FIN = 0.05
# Regulatory climate: an FDA import alert or GMP action can hold a supplier's shipments.
DISRUPT_REG = {"low": 0.0, "medium": 0.005, "high": 0.02}

# quality_failure is a noisy-OR of audit result, capacity utilization and regulatory climate
# (where FDA is finding GMP failures, lots are more likely to fail too).
QUALITY_LEAK = 0.01
QUALITY_AUDIT = {"pass": 0.0, "marginal": 0.04, "fail": 0.15}
QUALITY_UTIL_HIGH = 0.05
QUALITY_REG = {"low": 0.0, "medium": 0.02, "high": 0.06}

# P(late_short_delivery = yes | supply_disruption, quality_failure, dual_sourced)
LATE_CPT = {
    ("no", "no", "no"): 0.03,
    ("no", "no", "yes"): 0.03,
    ("yes", "no", "no"): 0.85,
    ("yes", "no", "yes"): 0.35,
    ("no", "yes", "no"): 0.60,
    ("no", "yes", "yes"): 0.25,
    ("yes", "yes", "no"): 0.95,
    ("yes", "yes", "yes"): 0.50,
}

# P(downstream_stockout = yes | late_short_delivery, visibility)
STOCKOUT_CPT = {
    ("no", "no"): 0.005,
    ("no", "yes"): 0.003,
    ("yes", "no"): 0.40,
    ("yes", "yes"): 0.15,
}

# Disruption duration: lognormal (median weeks by cause, shared sigma). Suppliers in the
# visibility program are found and worked around sooner.
DURATION_MEDIAN = {"geopolitical": 6.0, "natural_hazard": 3.0, "financial": 8.0, "regulatory": 10.0,
                   "other": 2.0}  # regulatory: an import hold lasts until FDA accepts the remediation
DURATION_SIGMA = 0.5
VISIBILITY_DURATION_MULT = 0.6
CAUSE_CATEGORY = {  # Wang & Jie (2019) risk category of each disruption cause
    "geopolitical": "External: environmental",
    "natural_hazard": "External: environmental",
    "financial": "Internal: financial",
    "regulatory": "External: environmental",  # legal and regulatory environment
    "other": "External: supply",
}

# Shipments: a late/short delivery stretches lead time and cuts the quantity.
LATE_LT_MULT = (1.5, 2.5)
SHORT_QTY_FRAC = (0.3, 0.8)
BACKUP_BATCH_EVERY = 4  # SUP_INT_B ships small qualification batches to keep its status
BACKUP_BATCH_QTY = 100


def p_supply_disruption(geo, hazard, fin, reg):
    q = (1 - DISRUPT_LEAK) * (1 - DISRUPT_GEO[geo]) * (1 - DISRUPT_REG[reg])
    q *= (1 - DISRUPT_HAZARD) if hazard == "yes" else 1
    q *= (1 - DISRUPT_FIN) if fin == "yes" else 1
    return 1 - q


def p_quality_failure(audit, util, reg):
    q = (1 - QUALITY_LEAK) * (1 - QUALITY_AUDIT[audit]) * (1 - QUALITY_REG[reg])
    q *= (1 - QUALITY_UTIL_HIGH) if util == "high" else 1
    return 1 - q


def ground_truth_cpts():
    """True P(child = yes | parents) for every non-root BN variable, keyed by parent states."""
    s = net.BN_STATES

    def key(**kw):
        return ",".join(f"{k}={v}" for k, v in kw.items())

    return {
        "supply_disruption": {
            key(geopolitical_risk=g, natural_hazard=h, financial_stress=f, regulatory_risk=r):
            p_supply_disruption(g, h, f, r)
            for g, h, f, r in product(s["geopolitical_risk"], s["natural_hazard"], s["financial_stress"],
                                      s["regulatory_risk"])
        },
        "quality_failure": {
            key(quality_audit=a, capacity_util=u, regulatory_risk=r): p_quality_failure(a, u, r)
            for a, u, r in product(s["quality_audit"], s["capacity_util"], s["regulatory_risk"])
        },
        "late_short_delivery": {
            key(supply_disruption=d, quality_failure=q, dual_sourced=ds): p for (d, q, ds), p in LATE_CPT.items()
        },
        "downstream_stockout": {
            key(late_short_delivery=l, visibility=v): p for (l, v), p in STOCKOUT_CPT.items()
        },
    }


# --- Samplers -------------------------------------------------------------------------
def markov_binary(rng, n, p_enter, p_exit):
    out = np.zeros(n, dtype=bool)
    out[0] = rng.random() < p_enter / (p_enter + p_exit)  # start from the stationary mix
    for t in range(1, n):
        p = (1 - p_exit) if out[t - 1] else p_enter
        out[t] = rng.random() < p
    return out


def yes_no(mask):
    return np.where(mask, "yes", "no")


def build_supplier_weekly(rng, weeks, dates, geo_by_supplier, hazard_by_supplier, reg_by_supplier):
    """geo_by_supplier / hazard_by_supplier / reg_by_supplier: the observed weekly root states per
    supplier, from risk.external.gpr_states, hazard_states and regulatory_states."""
    n = len(weeks)
    region_of = {nid: region for nid, _, tier, region, *_ in net.NODES if tier == "supplier"}

    rows = []
    events = []
    for sup in net.SUPPLIERS:
        region = region_of[sup]
        geo = geo_by_supplier[sup]
        hazard = hazard_by_supplier[sup]
        reg = reg_by_supplier[sup]

        fin = yes_no(markov_binary(rng, n, *FIN_CHAIN[sup]))

        audit_quarterly = rng.choice(net.BN_STATES["quality_audit"], size=n // 13 + 1, p=AUDIT_MIX[sup])
        audit = audit_quarterly[np.arange(n) // 13]

        util = np.where(markov_binary(rng, n, *UTIL_CHAIN), "high", "normal")

        dual = np.full(n, "yes" if DUAL_SOURCED[sup] else "no")
        vis_from = VISIBILITY_FROM[sup]
        vis = yes_no(np.arange(n) >= vis_from) if vis_from is not None else np.full(n, "no")

        # Supply disruption: noisy-OR, sampling each driver's trigger so we know the cause.
        triggers = {
            "other": rng.random(n) < DISRUPT_LEAK,
            "geopolitical": rng.random(n) < np.vectorize(DISRUPT_GEO.get)(geo),
            "natural_hazard": (hazard == "yes") & (rng.random(n) < DISRUPT_HAZARD),
            "financial": (fin == "yes") & (rng.random(n) < DISRUPT_FIN),
            "regulatory": rng.random(n) < np.vectorize(DISRUPT_REG.get)(reg),
        }
        trig = np.column_stack(list(triggers.values()))
        disruption = trig.any(axis=1)

        p_q = np.array([p_quality_failure(a, u, r) for a, u, r in zip(audit, util, reg)])
        quality = rng.random(n) < p_q

        p_late = np.array(
            [LATE_CPT[(d, q, ds)] for d, q, ds in zip(yes_no(disruption), yes_no(quality), dual)]
        )
        late = rng.random(n) < p_late

        p_stock = np.array([STOCKOUT_CPT[(l, v)] for l, v in zip(yes_no(late), vis)])
        stockout = rng.random(n) < p_stock

        rows.append(
            pd.DataFrame(
                {
                    "week": weeks,
                    "week_start": dates.strftime("%Y-%m-%d"),
                    "supplier_id": sup,
                    "region": region,
                    "geopolitical_risk": geo,
                    "natural_hazard": hazard,
                    "regulatory_risk": reg,
                    "financial_stress": fin,
                    "quality_audit": audit,
                    "capacity_util": util,
                    "dual_sourced": dual,
                    "visibility": vis,
                    "supply_disruption": yes_no(disruption),
                    "quality_failure": yes_no(quality),
                    "late_short_delivery": yes_no(late),
                    "downstream_stockout": yes_no(stockout),
                }
            )
        )

        # One event per disruption episode. A trigger that fires while an episode is still
        # running is absorbed into it (the supplier is already down). If several drivers
        # fired at once, pick one as the cause.
        causes = list(triggers)
        busy_until = -1
        for t in np.flatnonzero(disruption):
            if t < busy_until:
                continue
            fired = [c for c, hit in zip(causes, trig[t]) if hit]
            cause = fired[rng.integers(len(fired))]
            median = DURATION_MEDIAN[cause] * (VISIBILITY_DURATION_MULT if vis[t] == "yes" else 1)
            duration = max(1, int(round(rng.lognormal(np.log(median), DURATION_SIGMA))))
            busy_until = t + duration
            events.append(
                {
                    "node_id": sup,
                    "start_week": int(weeks[t]),
                    "start_date": dates[t].strftime("%Y-%m-%d"),
                    "duration_wk": duration,
                    "cause": cause,
                    "cause_category": CAUSE_CATEGORY[cause],
                    "visibility": vis[t],
                }
            )

    supplier_weekly = pd.concat(rows, ignore_index=True)
    events = pd.DataFrame(events).sort_values(["start_week", "node_id"], ignore_index=True)
    return supplier_weekly, events


def build_demand(rng, weeks, dates):
    t = weeks.astype(float)
    mean_total = (
        net.DEMAND_BASE
        * (1 + net.DEMAND_TREND) ** (t / 52)
        * (1 + net.DEMAND_SEASON_AMP * np.sin(2 * np.pi * t / 52))
    )
    spike = np.where(rng.random(len(t)) < net.DEMAND_SPIKE_P, net.DEMAND_SPIKE_MULT, 1.0)
    sigma = np.sqrt(np.log(1 + net.DEMAND_CV**2))
    frames = []
    for dc, share in net.DC_DEMAND_SHARE.items():
        noise = rng.lognormal(-sigma**2 / 2, sigma, len(t))
        frames.append(
            pd.DataFrame(
                {
                    "week": weeks,
                    "week_start": dates.strftime("%Y-%m-%d"),
                    "dc_id": dc,
                    "demand_units": np.round(mean_total * share * spike * noise).astype(int),
                }
            )
        )
    return pd.concat(frames, ignore_index=True).sort_values(["week", "dc_id"], ignore_index=True)


def lognormal_params(mean, sd):
    sigma2 = np.log(1 + (sd / mean) ** 2)
    return np.log(mean) - sigma2 / 2, np.sqrt(sigma2)


def build_shipments(rng, weeks, dates, supplier_weekly, demand):
    weekly_total = demand.groupby("week")["demand_units"].sum().reindex(weeks).to_numpy()
    sw = supplier_weekly.set_index(["supplier_id", "week"])
    dc_demand = demand.pivot(index="week", columns="dc_id", values="demand_units")
    rows = []
    for from_node, to_node, mode, lt_mean, lt_sd in net.LANES:
        mu, sigma = lognormal_params(lt_mean, lt_sd)
        is_supplier = from_node in net.SUPPLIERS
        for i, wk in enumerate(weeks):
            if from_node == "SUP_INT_B" and wk % BACKUP_BATCH_EVERY:
                continue
            if from_node == "SUP_INT_B":
                qty = BACKUP_BATCH_QTY
            elif to_node in net.DCS:
                qty = int(dc_demand.at[wk, to_node])
            else:
                qty = int(round(weekly_total[i] * rng.normal(1, 0.05)))
            actual = rng.lognormal(mu, sigma)
            rejected = 0
            otif = True
            if is_supplier:
                rec = sw.loc[(from_node, wk)]
                if rec["late_short_delivery"] == "yes":
                    otif = False
                    actual *= rng.uniform(*LATE_LT_MULT)
                    qty = int(round(qty * rng.uniform(*SHORT_QTY_FRAC)))
                if rec["quality_failure"] == "yes":
                    otif = False
                    rejected = qty
            rows.append(
                {
                    "from_node": from_node,
                    "to_node": to_node,
                    "mode": mode,
                    "ship_week": int(wk),
                    "ship_date": dates[i].strftime("%Y-%m-%d"),
                    "qty": qty,
                    "planned_lt_wk": lt_mean,
                    "actual_lt_wk": round(float(actual), 2),
                    "rejected_qty": rejected,
                    "on_time_in_full": otif,
                }
            )
    df = pd.DataFrame(rows).sort_values(["ship_week", "from_node", "to_node"], ignore_index=True)
    df.insert(0, "shipment_id", [f"SH{i:06d}" for i in range(1, len(df) + 1)])
    return df


def build_inventory_policy(demand):
    # Starting inventory for the forecast year: safety stock plus one review period,
    # at the average demand of the last 13 weeks of history.
    recent = demand.groupby("week")["demand_units"].sum().tail(13).mean()
    rows = []
    for node_id, buffer, ss_wk, review_wk, value in net.INVENTORY_POLICY:
        rows.append(
            {
                "node_id": node_id,
                "buffer": buffer,
                "safety_stock_wk": ss_wk,
                "review_period_wk": review_wk,
                "starting_inventory": int(round((ss_wk + review_wk) * recent)),
                "unit_value_usd": value,
            }
        )
    return pd.DataFrame(rows)


def build_ground_truth(supplier_weekly):
    return {
        "description": "True parameters used to generate the synthetic data. For validation only.",
        "seed": net.SEED,
        "cpts_p_yes": ground_truth_cpts(),
        "observed_roots": {
            "note": "These three root nodes are observed from public data, not sampled from a parametric "
            "model. Their CPTs are the empirical frequencies in root_frequencies.",
            "geopolitical_risk": {
                "source_file": "data/raw/gpr_monthly.csv",
                "source": "Caldara & Iacoviello (2022) country GPR index",
                "supplier_column": {sup: f"GPRC_{iso3}" for sup, iso3 in ext.SUPPLIER_COUNTRY.items()},
                "transform": "log, then z-score against the country's own baseline window",
                "baseline": list(ext.GPR_BASELINE),
                "log_transform": ext.GPR_LOG_TRANSFORM,
                "z_cutoffs_low_medium_high": list(ext.GPR_Z_CUTOFFS),
                "monthly_to_weekly": "each week takes the value of the month it starts in",
            },
            "natural_hazard": {
                "source_file": "data/raw/gdacs_events.csv",
                "source": "GDACS Orange/Red alerts",
                "event_types": ext.GDACS_EVENT_TYPES,
                "alert_levels": ext.GDACS_ALERT_LEVELS,
                "radius_km": ext.HAZARD_RADIUS_KM,
                "rule": "yes if a qualifying event's active dates overlap the week and its GDACS point "
                "is within the type's radius of the supplier's city (haversine)",
                **({"footprint_file": "data/raw/gdacs_tc_footprints.json",
                    "tc_footprint_class": ext.TC_FOOTPRINT_CLASS,
                    "tc_rule": "a tropical cyclone with a footprint counts when the city is inside it"}
                   if ext.USE_TC_FOOTPRINTS else {}),
            },
            "regulatory_risk": {
                "source_file": "data/raw/fda_import_alert_66_40.csv",
                "source": "FDA Import Alert 66-40 Red List (drug GMP failures), live page plus "
                "Wayback Machine snapshots",
                "supplier_country": ext.SUPPLIER_COUNTRY,
                "rule": "count of the country's firms listed in the window before the week starts",
                "window_days": ext.FDA_WINDOW_DAYS,
                "count_cutoffs_low_medium_high": list(ext.FDA_COUNT_CUTOFFS),
            },
        },
        "synthetic_drivers": {
            "financial_stress": {
                "model": "two-state weekly Markov chain per supplier, started from its stationary mix",
                "states": ["no", "yes"],
                "by_supplier": {sup: {"p_enter": pe, "p_exit": px} for sup, (pe, px) in FIN_CHAIN.items()},
            },
            "capacity_util": {
                "model": "two-state weekly Markov chain, same for every supplier, started from its stationary mix",
                "states": ["normal", "high"],
                "p_enter": UTIL_CHAIN[0],
                "p_exit": UTIL_CHAIN[1],
            },
            "quality_audit": {
                "model": "redrawn every quarter (13 weeks), independent of the previous result",
                "weeks_per_draw": 13,
                "p_by_supplier": {sup: dict(zip(net.BN_STATES["quality_audit"], p)) for sup, p in AUDIT_MIX.items()},
            },
            "dual_sourced": DUAL_SOURCED,
            "visibility_from_week": VISIBILITY_FROM,
        },
        "noisy_or_triggers": {
            "supply_disruption": {
                "leak": DISRUPT_LEAK,
                "geopolitical_risk": DISRUPT_GEO,
                "natural_hazard": {"no": 0.0, "yes": DISRUPT_HAZARD},
                "financial_stress": {"no": 0.0, "yes": DISRUPT_FIN},
                "regulatory_risk": DISRUPT_REG,
            },
            "quality_failure": {
                "leak": QUALITY_LEAK,
                "quality_audit": QUALITY_AUDIT,
                "capacity_util": {"normal": 0.0, "high": QUALITY_UTIL_HIGH},
                "regulatory_risk": QUALITY_REG,
            },
        },
        "root_frequencies": {
            col: supplier_weekly[col].value_counts(normalize=True).round(4).to_dict()
            for col in ["geopolitical_risk", "natural_hazard", "regulatory_risk", "financial_stress", "quality_audit",
                        "capacity_util", "dual_sourced", "visibility"]
        },
        "disruption_duration": {
            "distribution": "lognormal",
            "median_wk_by_cause": DURATION_MEDIAN,
            "sigma": DURATION_SIGMA,
            "visibility_multiplier": VISIBILITY_DURATION_MULT,
        },
        "lead_time_wk": {f"{f}->{t}": {"mean": m, "sd": s} for f, t, _, m, s in net.LANES},
        "demand": {
            "base_per_week": net.DEMAND_BASE,
            "trend_per_year": net.DEMAND_TREND,
            "season_amplitude": net.DEMAND_SEASON_AMP,
            "cv": net.DEMAND_CV,
            "spike_probability": net.DEMAND_SPIKE_P,
            "spike_multiplier": net.DEMAND_SPIKE_MULT,
            "dc_share": net.DC_DEMAND_SHARE,
        },
    }


def generate(out_dir=net.DATA_DIR, seed=net.SEED):
    rng = np.random.default_rng(seed)
    weeks = np.arange(net.N_WEEKS)
    dates = pd.date_range(net.START_DATE, periods=net.N_WEEKS, freq="7D")

    nodes = pd.DataFrame(net.NODES, columns=net.NODE_COLUMNS)
    nodes["weekly_capacity"] = nodes["weekly_capacity"].astype("Int64")
    lanes = pd.DataFrame(net.LANES, columns=net.LANE_COLUMNS)
    gpr, gdacs, footprints = ext.load_caches()  # history weeks only; later rows are kept for backtesting
    fda = ext.load_fda_cache()
    supplier_weekly, events = build_supplier_weekly(
        rng, weeks, dates, ext.gpr_states(gpr, dates), ext.hazard_states(gdacs, dates, footprints),
        ext.regulatory_states(fda, dates),
    )
    demand = build_demand(rng, weeks, dates)
    shipments = build_shipments(rng, weeks, dates, supplier_weekly, demand)

    # Units lost: the supplier's typical weekly volume times the event length.
    vol = shipments.groupby("from_node")["qty"].median()
    events["units_lost"] = (events["duration_wk"] * events["node_id"].map(vol)).astype(int)
    events.insert(0, "event_id", [f"EV{i:04d}" for i in range(1, len(events) + 1)])

    tables = {
        "nodes": nodes,
        "lanes": lanes,
        "supplier_weekly": supplier_weekly,
        "disruption_events": events,
        "shipments": shipments,
        "demand_weekly": demand,
        "inventory_policy": build_inventory_policy(demand),
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out_dir / f"{name}.csv", index=False, lineterminator="\n")
    with open(out_dir / "ground_truth.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(build_ground_truth(supplier_weekly), f, indent=2)
    return tables


if __name__ == "__main__":
    for name, df in generate().items():
        print(f"{name:18s} {len(df):>6,d} rows")
