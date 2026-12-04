"""Monte Carlo simulation of the Product X supply network over the next 52 weeks.

Each run plays the network forward week by week:
  1. shipments in transit arrive (quality-rejected lots arrive as zero usable units)
  2. supplier disruptions start (probability from the Bayesian network hand-off) and run
     for a sampled duration
  3. patient demand is served from finished goods at the distribution centers; whatever
     cannot be served is lost (a shortage)
  4. each site produces up to its order-up-to level, limited by capacity and by the
     input materials on hand
  5. suppliers ship what the sites order unless they are disrupted; a dual-sourced
     material shifts volume to the other supplier when one is down

All runs are simulated at once with numpy arrays of shape (n_runs, ...).

Inputs are fitted from the history tables: lead times from shipments, disruption
durations from disruption_events, demand from demand_weekly, inventory policy from
inventory_policy. Disruption and quality-failure probabilities come from the BN.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from risk import network as net

HORIZON = 52
MAX_LT = 26  # cap on any sampled lead time, weeks
MATERIALS = ["api_sm", "intermediate", "excipient", "packaging"]
BUFFERS = MATERIALS + ["api", "drug_product", "finished_goods"]
SITE_ORDER = ["MFG_PKG", "MFG_DP", "MFG_API"]  # downstream first
CAUSES = ["geopolitical", "natural_hazard", "financial", "other"]


# --- Data loading and fitting ----------------------------------------------------------
def load_tables(data_dir=net.DATA_DIR):
    names = ["nodes", "lanes", "shipments", "disruption_events", "demand_weekly", "inventory_policy"]
    return {n: pd.read_csv(data_dir / f"{n}.csv") for n in names}


def fit_lead_times(shipments):
    """Lognormal (mu, sigma) of normal-operations lead time per origin node, from
    on-time-in-full shipments (disruptions are simulated separately)."""
    ok = shipments[shipments["on_time_in_full"]]
    log_lt = np.log(ok["actual_lt_wk"].clip(lower=0.05))
    g = log_lt.groupby(ok["from_node"])
    return pd.DataFrame({"mu": g.mean(), "sigma": g.std(ddof=1), "n": g.size()})


def fit_durations(events):
    """Disruption duration model: log(weeks) = cause effect + visibility effect + noise.

    Returns cause mix, per-cause median (no visibility), residual sigma and the
    multiplicative effect of being in the visibility program.
    """
    y = np.log(events["duration_wk"].to_numpy(float))
    X = np.column_stack(
        [events["cause"].eq(c).to_numpy(float) for c in CAUSES] + [events["visibility"].eq("yes").to_numpy(float)]
    )
    present = X.any(axis=0)
    present[-1] = True
    beta, *_ = np.linalg.lstsq(X[:, present], y, rcond=None)
    full = np.zeros(X.shape[1])
    full[present] = beta
    resid = y - X @ full
    dof = max(len(y) - present.sum(), 1)
    mix = events["cause"].value_counts(normalize=True).reindex(CAUSES, fill_value=0.0)
    mu = full[: len(CAUSES)]
    mu[~present[: len(CAUSES)]] = np.average(mu[present[: len(CAUSES)]], weights=mix[present[: len(CAUSES)]])
    return {
        "cause_p": mix.to_numpy(),
        "mu": mu,
        "sigma": float(np.sqrt((resid**2).sum() / dof)),
        "vis_mult": float(np.exp(full[-1])),
    }


def fit_demand(demand, horizon=HORIZON):
    """Log-linear trend + annual seasonality on total weekly demand, with rare spikes.

    Returns the forecast mean for the next `horizon` weeks, the week-to-week sigma
    (log scale) and the spike probability and size, plus the fitted history.
    """
    total = demand.groupby("week")["demand_units"].sum()
    t = total.index.to_numpy(float)
    y = np.log(total.to_numpy(float))

    def design(t):
        w = 2 * np.pi * t / 52
        return np.column_stack([np.ones_like(t), t, np.sin(w), np.cos(w)])

    beta, *_ = np.linalg.lstsq(design(t), y, rcond=None)
    resid = y - design(t) @ beta
    mad = np.median(np.abs(resid - np.median(resid))) * 1.4826
    spike = resid > 3 * mad
    beta, *_ = np.linalg.lstsq(design(t[~spike]), y[~spike], rcond=None)  # refit without spikes
    resid = y - design(t) @ beta
    t_future = np.arange(t[-1] + 1, t[-1] + 1 + horizon)
    sigma = float(resid[~spike].std(ddof=4))
    return {
        "mean": np.exp(design(t_future) @ beta + sigma**2 / 2),
        "sigma": sigma,
        "spike_p": float(spike.mean()),
        "spike_mult": float(np.exp(resid[spike].mean())) if spike.any() else 1.0,
        "history": pd.DataFrame(
            {"week": t.astype(int), "actual": total.to_numpy(), "fitted": np.exp(design(t) @ beta), "spike": spike}
        ),
        "future_weeks": t_future.astype(int),
    }


# --- Inputs and scenarios ---------------------------------------------------------------
@dataclass
class MCInputs:
    p_disruption: np.ndarray  # (n_suppliers, horizon), suppliers in net.SUPPLIERS order
    p_quality: np.ndarray  # (n_suppliers, horizon)
    lead_time: pd.DataFrame  # index node_id, columns mu, sigma
    durations: dict
    demand: dict
    policy: pd.DataFrame  # index buffer
    capacity: dict  # node_id -> packs/week
    visibility: dict  # supplier -> bool, current visibility-program membership
    horizon: int = HORIZON


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str = ""
    backup_share: float = 0.0  # share of intermediate ordered from the backup supplier
    extra_fg_ss_wk: float = 0.0  # extra finished-goods safety stock, weeks of demand
    visibility_all: bool = False  # every supplier joins the visibility program
    disruption_mult: float = 1.0  # scales all disruption probabilities (sanity checks)


SCENARIOS = [
    Scenario("Baseline", "Current network: single-source intermediate from China, 4 weeks FG safety stock."),
    Scenario(
        "Dual-source intermediate",
        "Qualify the EU backup and order 30% of the intermediate from it; either supplier "
        "picks up the other's volume (up to capacity) during a disruption.",
        backup_share=0.3,
    ),
    Scenario("+4 weeks safety stock", "Hold 8 instead of 4 weeks of finished goods.", extra_fg_ss_wk=4),
    Scenario(
        "Visibility for all suppliers",
        "Every supplier shares inventory and forecast data, so disruptions are spotted and "
        "worked around sooner (duration effect estimated from history).",
        visibility_all=True,
    ),
]


def build_inputs(tables, p_disruption, p_quality, supplier_state):
    """Assemble simulation inputs from the history tables and the BN hand-off.

    `p_disruption` / `p_quality` are [supplier x week] DataFrames from bayes_net.handoff;
    `supplier_state` is its summary DataFrame (for current visibility membership).
    """
    nodes = tables["nodes"].set_index("node_id")
    policy = tables["inventory_policy"].set_index("buffer")
    vis = supplier_state.set_index("supplier_id")["visibility"].eq("yes").to_dict()
    return MCInputs(
        p_disruption=p_disruption.loc[net.SUPPLIERS].to_numpy(),
        p_quality=p_quality.loc[net.SUPPLIERS].to_numpy(),
        lead_time=fit_lead_times(tables["shipments"]),
        durations=fit_durations(tables["disruption_events"]),
        demand=fit_demand(tables["demand_weekly"], p_disruption.shape[1]),
        policy=policy,
        capacity=nodes["weekly_capacity"].dropna().astype(float).to_dict(),
        visibility=vis,
        horizon=p_disruption.shape[1],
    )


# --- Simulation -------------------------------------------------------------------------
def _supplier_shares(scenario):
    """Planned share of each material ordered from each supplier."""
    shares = {m: {s: 0.0 for s, mm in net.SUPPLIER_MATERIAL.items() if mm == m} for m in MATERIALS}
    shares["api_sm"]["SUP_API_A"] = 1.0
    shares["excipient"]["SUP_EXC"] = 1.0
    shares["packaging"]["SUP_PKG"] = 1.0
    shares["intermediate"]["SUP_INT"] = 1 - scenario.backup_share
    shares["intermediate"]["SUP_INT_B"] = scenario.backup_share
    return shares


def _replenishment_lead_time(inputs, buffer, shares):
    """Expected weeks from order to arrival for each buffer (used for order-up-to levels).
    For purchased materials this is the share-weighted mean over the suppliers used."""
    lt = inputs.lead_time
    if buffer in MATERIALS:
        mean_lt = sum(
            sh * np.exp(lt.loc[s, "mu"] + lt.loc[s, "sigma"] ** 2 / 2) for s, sh in shares[buffer].items()
        )
        return max(1, int(round(mean_lt)))
    site = next(s for s, cfg in net.SITES.items() if cfg["output"] == buffer)
    transit = max(1, int(round(np.exp(lt.loc[site, "mu"]))))
    return net.SITES[site]["prod_time"] + transit


def simulate(inputs, scenario=SCENARIOS[0], n_runs=5000, seed=0):
    rng = np.random.default_rng(seed)
    H, N = inputs.horizon, n_runs
    sups = net.SUPPLIERS
    s_idx = {s: i for i, s in enumerate(sups)}
    dem = inputs.demand
    d_bar = float(dem["mean"].mean())

    # Demand paths.
    noise = rng.lognormal(-dem["sigma"] ** 2 / 2, dem["sigma"], (N, H))
    spikes = np.where(rng.random((N, H)) < dem["spike_p"], dem["spike_mult"], 1.0)
    demand = dem["mean"][None, :] * noise * spikes

    # Inventory targets (order-up-to) and starting state, in steady state.
    shares = _supplier_shares(scenario)
    lead = {b: _replenishment_lead_time(inputs, b, shares) for b in BUFFERS}
    ss = inputs.policy["safety_stock_wk"].to_dict()
    review = inputs.policy["review_period_wk"].to_dict()
    ss["finished_goods"] += scenario.extra_fg_ss_wk
    target = {b: d_bar * (lead[b] + review[b] + ss[b]) for b in BUFFERS}
    on_hand = {b: np.full(N, d_bar * (ss[b] + review[b])) for b in BUFFERS}
    T = H + MAX_LT + 12
    arrive_ok = {b: np.zeros((N, T)) for b in BUFFERS}  # usable units arriving
    arrive_all = {b: np.zeros((N, T)) for b in BUFFERS}  # shipped units arriving (on-order)
    on_order = {b: np.zeros(N) for b in BUFFERS}
    for b in BUFFERS:  # orders already in transit at the start
        arrive_ok[b][:, : lead[b]] = d_bar
        arrive_all[b][:, : lead[b]] = d_bar
        on_order[b][:] = d_bar * lead[b]

    # Disruption duration sampler.
    dur = inputs.durations
    vis_mult = np.array(
        [dur["vis_mult"] if (scenario.visibility_all or inputs.visibility.get(s, False)) else 1.0 for s in sups]
    )
    p_dis = np.clip(inputs.p_disruption * scenario.disruption_mult, 0, 1)

    remaining = np.zeros((N, len(sups)), dtype=int)
    disrupted_weeks = np.zeros((N, len(sups)), dtype=int)
    fg_on_hand = np.zeros((N, H))
    short = np.zeros((N, H))
    inv_value = np.zeros((N, H))
    values = inputs.policy["unit_value_usd"].to_dict()
    rows = np.arange(N)

    for t in range(H):
        # 1. arrivals
        for b in BUFFERS:
            on_hand[b] += arrive_ok[b][:, t]
            on_order[b] -= arrive_all[b][:, t]

        # 2. disruptions
        starts = (remaining == 0) & (rng.random((N, len(sups))) < p_dis[:, t][None, :])
        if starts.any():
            r, c = np.nonzero(starts)
            cause = rng.choice(len(CAUSES), size=len(r), p=dur["cause_p"])
            weeks = np.exp(dur["mu"][cause] + dur["sigma"] * rng.standard_normal(len(r))) * vis_mult[c]
            remaining[r, c] = np.maximum(1, np.round(weeks)).astype(int)
        down = remaining > 0
        disrupted_weeks += down

        # 3. serve demand
        served = np.minimum(on_hand["finished_goods"], demand[:, t])
        short[:, t] = demand[:, t] - served
        on_hand["finished_goods"] -= served

        # 4. production, downstream first
        for site in SITE_ORDER:
            cfg = net.SITES[site]
            out = cfg["output"]
            need = np.maximum(0, target[out] - on_hand[out] - on_order[out])
            make = np.minimum(need, inputs.capacity[site])
            for i in cfg["inputs"]:
                make = np.minimum(make, on_hand[i])
            for i in cfg["inputs"]:
                on_hand[i] -= make
            arrive_ok[out][:, t + lead[out]] += make
            arrive_all[out][:, t + lead[out]] += make
            on_order[out] += make

        # 5. supplier shipments
        for m in MATERIALS:
            need = np.maximum(0, target[m] - on_hand[m] - on_order[m])
            active = [s for s, sh in shares[m].items() if sh > 0]
            cap = {s: np.where(down[:, s_idx[s]], 0.0, inputs.capacity[s]) for s in active}
            ship = {s: np.minimum(need * shares[m][s], cap[s]) for s in active}
            gap = need - sum(ship.values())
            for s in active:  # other qualified suppliers pick up the gap
                extra = np.minimum(gap, cap[s] - ship[s])
                ship[s] += extra
                gap -= extra
            for s in active:
                qty = ship[s]
                if not qty.any():
                    continue
                mu, sigma = inputs.lead_time.loc[s, ["mu", "sigma"]]
                lt = np.clip(np.round(rng.lognormal(mu, sigma, N)), 1, MAX_LT).astype(int)
                rejected = rng.random(N) < inputs.p_quality[s_idx[s], t]
                arrive_all[m][rows, t + lt] += qty
                arrive_ok[m][rows, t + lt] += np.where(rejected, 0.0, qty)
                on_order[m] += qty

        remaining = np.maximum(remaining - 1, 0)
        fg_on_hand[:, t] = on_hand["finished_goods"]
        inv_value[:, t] = sum(on_hand[b] * values[b] for b in BUFFERS)

    total_demand = demand.sum(axis=1)
    units_short = short.sum(axis=1)
    return {
        "scenario": scenario,
        "demand": demand,
        "short": short,
        "fill_rate": 1 - units_short / total_demand,
        "units_short": units_short,
        "stockout_weeks": (short > 0.5).sum(axis=1),
        "patient_weeks_lost": units_short * net.PATIENT_WEEKS_PER_PACK,
        "revenue_lost": units_short * net.PACK_PRICE_USD,
        "weeks_of_cover": fg_on_hand / d_bar,
        "inventory_value": inv_value.mean(axis=1),
        "disrupted_weeks": pd.DataFrame(disrupted_weeks, columns=sups),
    }


def summarize(result):
    """Headline risk metrics for one simulation result."""
    loss = result["revenue_lost"]
    var95 = float(np.quantile(loss, 0.95))
    tail = loss[loss >= var95]
    return {
        "scenario": result["scenario"].name,
        "fill_rate_mean": float(result["fill_rate"].mean()),
        "fill_rate_p5": float(np.quantile(result["fill_rate"], 0.05)),
        "p_any_stockout": float((result["stockout_weeks"] > 0).mean()),
        "stockout_weeks_mean": float(result["stockout_weeks"].mean()),
        "units_short_mean": float(result["units_short"].mean()),
        "patient_weeks_lost_mean": float(result["patient_weeks_lost"].mean()),
        "revenue_at_risk_mean": float(loss.mean()),
        "revenue_at_risk_var95": var95,
        "revenue_at_risk_cvar95": float(tail.mean()) if len(tail) else var95,
        "inventory_value_mean": float(result["inventory_value"].mean()),
    }


def stockout_drivers(result):
    """Average weeks each supplier was disrupted, in runs that had a stockout vs. runs that
    did not. A big gap means that supplier's disruptions drive the stockouts."""
    so = result["stockout_weeks"] > 0
    dw = result["disrupted_weeks"]
    shares = _supplier_shares(result["scenario"])
    active = {s for m in shares.values() for s, sh in m.items() if sh > 0}
    out = pd.DataFrame(
        {
            "supplier_id": dw.columns,
            "active": [s in active for s in dw.columns],
            "disrupted_wk_stockout_runs": dw[so].mean().to_numpy() if so.any() else np.nan,
            "disrupted_wk_other_runs": dw[~so].mean().to_numpy() if (~so).any() else np.nan,
        }
    )
    out["gap_wk"] = out["disrupted_wk_stockout_runs"] - out["disrupted_wk_other_runs"]
    return out.sort_values("gap_wk", ascending=False, ignore_index=True)


def run_scenarios(inputs, scenarios=SCENARIOS, n_runs=5000, seed=0):
    """Simulate every scenario with the same seed (common random numbers)."""
    results = {sc.name: simulate(inputs, sc, n_runs, seed) for sc in scenarios}
    return results, pd.DataFrame([summarize(r) for r in results.values()])

