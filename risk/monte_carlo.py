"""Monte Carlo simulation of the Product X supply network over the next 52 weeks.

Each run plays the network forward week by week (after Schmitt & Singh, 2009):
  1. shipments in transit arrive (quality-rejected lots arrive as zero usable units)
  2. supplier disruptions start (probability from the Bayesian network hand-off) and run for a
     lognormal duration by cause; a stress test can force one supplier down instead
  3. patient demand is served from finished goods at the distribution centers. Patients left
     waiting from last week are served first; of this week's unmet demand a share waits one
     week (backorder) and the rest is lost, as is any backorder still unmet a week later
  4. each site produces up to its order-up-to level, limited by capacity and by the input
     materials on hand
  5. suppliers ship what the sites order unless they are disrupted. When a material is dual
     sourced, the other supplier picks up the missing volume, but only after a start delay and
     a ramp-up to its spare capacity, not instantly

All runs are simulated at once with numpy arrays of shape (n_runs, ...). Scenarios share a seed
(common random numbers), so differences between them come from the mitigation, not from luck.

Inputs are fitted from the history tables: lead times from shipments, disruption durations
from disruption_events, demand from demand_weekly, inventory policy from inventory_policy.
Disruption and quality-failure probabilities come from the Bayesian network.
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
CAUSES = ["geopolitical", "natural_hazard", "financial", "regulatory", "other"]

# Assumptions (stated on the Monte Carlo page, not fitted: the history has no backup switches or
# patient behaviour to learn from).
BACKUP_START_WK = 2  # weeks after a supplier goes down before the other source ships extra volume
BACKUP_RAMP_WK = 4  # weeks from then until it reaches its full spare capacity (linear ramp)
BACKORDER_SHARE = 0.5  # share of unmet demand whose patients wait one week; the rest is lost
SERVICE_TARGETS = (0.95, 0.99)  # weekly fill-rate thresholds reported


# --- Data loading and fitting ----------------------------------------------------------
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
        "n_events": len(events),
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
    outage: tuple | None = None  # (supplier, start week, weeks): a forced outage for stress tests
    outages: tuple = ()  # more forced outages, ((node, start week, weeks), ...); node: a supplier or a site


SCENARIOS = [
    Scenario("Baseline", "Current network: single-source intermediate from China, 4 weeks of finished-goods "
             "safety stock."),
    Scenario(
        "Dual-source intermediate",
        "Qualify the EU backup and order 30% of the intermediate from it. When one source goes down, the "
        f"other ships extra volume after {BACKUP_START_WK} weeks and ramps up to its spare capacity over "
        f"{BACKUP_RAMP_WK} more weeks.",
        backup_share=0.3,
    ),
    Scenario("+4 weeks safety stock", "Hold 8 instead of 4 weeks of finished goods.", extra_fg_ss_wk=4),
    Scenario(
        "Visibility for all suppliers",
        "Every supplier shares inventory and forecast data, so disruptions are spotted and worked "
        "around sooner (duration effect estimated from history).",
        visibility_all=True,
    ),
]

STRESS_SUPPLIER, STRESS_START_WK, STRESS_WEEKS = "SUP_INT", 4, 6


def stress_scenario(supplier=STRESS_SUPPLIER, start=STRESS_START_WK, weeks=STRESS_WEEKS, base=SCENARIOS[0]):
    """A deterministic outage on top of a scenario: `supplier` is down for `weeks` from `start`."""
    return Scenario(f"{base.name}: {supplier} down {weeks} weeks", base.description, base.backup_share,
                    base.extra_fg_ss_wk, base.visibility_all, base.disruption_mult, (supplier, start, weeks))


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


def backup_ramp(weeks_down):
    """Share of spare capacity the other source can ship, by how many weeks its partner has been
    down: nothing for the first BACKUP_START_WK weeks, then a linear ramp to 100%."""
    return np.clip((weeks_down - BACKUP_START_WK) / BACKUP_RAMP_WK, 0.0, 1.0)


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
    forced = np.zeros((H, len(sups)), dtype=bool)
    site_ids = list(net.SITES)
    site_down = np.zeros((H, len(site_ids)), dtype=bool)  # forced site outages: no production
    for node, start, weeks in ([scenario.outage] if scenario.outage else []) + list(scenario.outages):
        if node in s_idx:
            forced[start : start + weeks, s_idx[node]] = True
        else:
            site_down[start : start + weeks, site_ids.index(node)] = True

    remaining = np.zeros((N, len(sups)), dtype=int)
    weeks_down = np.zeros((N, len(sups)), dtype=int)  # consecutive weeks each supplier has been down
    disrupted_weeks = np.zeros((N, len(sups)), dtype=int)
    backlog = np.zeros(N)
    fg_on_hand = np.zeros((N, H))
    short = np.zeros((N, H))  # demand not served in the week it arose
    lost = np.zeros((N, H))  # demand never served
    inv_value = np.zeros((N, H))
    p_down = np.zeros((H, len(sups)))  # share of runs with each supplier down, by week
    p_low = np.zeros((H, len(BUFFERS)))  # share of runs with each buffer under a week of demand, by week
    values = inputs.policy["unit_value_usd"].to_dict()
    rows = np.arange(N)
    lt_mu = inputs.lead_time.loc[sups, "mu"].to_numpy()[None, :]
    lt_sigma = inputs.lead_time.loc[sups, "sigma"].to_numpy()[None, :]

    for t in range(H):
        # 1. arrivals
        for b in BUFFERS:
            on_hand[b] += arrive_ok[b][:, t]
            on_order[b] -= arrive_all[b][:, t]

        # This week's random numbers, drawn in full whether or not they are used, so every
        # scenario and stress test sees the same draws (common random numbers stay aligned).
        u_start = rng.random((N, len(sups)))
        cause_all = rng.choice(len(CAUSES), size=(N, len(sups)), p=dur["cause_p"])
        z_dur = rng.standard_normal((N, len(sups)))
        lt_all = np.clip(np.round(np.exp(lt_mu + lt_sigma * rng.standard_normal((N, len(sups))))), 1, MAX_LT).astype(int)
        rejected_all = rng.random((N, len(sups))) < inputs.p_quality[:, t][None, :]

        # 2. disruptions
        starts = (remaining == 0) & (u_start < p_dis[:, t][None, :])
        if starts.any():
            r, c = np.nonzero(starts)
            cause = cause_all[r, c]
            weeks = np.exp(dur["mu"][cause] + dur["sigma"] * z_dur[r, c]) * vis_mult[c]
            remaining[r, c] = np.maximum(1, np.round(weeks)).astype(int)
        down = (remaining > 0) | forced[t][None, :]
        weeks_down = np.where(down, weeks_down + 1, 0)
        disrupted_weeks += down

        # 3. serve demand: last week's waiting patients first, then this week's demand
        fg = on_hand["finished_goods"]
        served_late = np.minimum(fg, backlog)
        lost[:, t] += backlog - served_late
        fg -= served_late
        served = np.minimum(fg, demand[:, t])
        fg -= served
        unmet = demand[:, t] - served
        short[:, t] = unmet
        backlog = unmet * BACKORDER_SHARE
        lost[:, t] += unmet - backlog
        on_hand["finished_goods"] = fg

        # 4. production, downstream first
        for site in SITE_ORDER:
            cfg = net.SITES[site]
            out = cfg["output"]
            need = np.maximum(0, target[out] - on_hand[out] - on_order[out])
            make = np.minimum(need, 0.0 if site_down[t, site_ids.index(site)] else inputs.capacity[site])
            for i in cfg["inputs"]:
                make = np.minimum(make, on_hand[i])
            for i in cfg["inputs"]:
                on_hand[i] -= make
            arrive_ok[out][:, t + lead[out]] += make
            arrive_all[out][:, t + lead[out]] += make
            on_order[out] += make

        # 5. supplier shipments; the other qualified source covers a gap only after its ramp-up
        for m in MATERIALS:
            need = np.maximum(0, target[m] - on_hand[m] - on_order[m])
            active = [s for s, sh in shares[m].items() if sh > 0]
            cap = {s: np.where(down[:, s_idx[s]], 0.0, inputs.capacity[s]) for s in active}
            ship = {s: np.minimum(need * shares[m][s], cap[s]) for s in active}
            gap = need - sum(ship.values())
            for s in active:
                partners = [weeks_down[:, s_idx[o]] for o in active if o != s]
                partners_down = np.max(partners, axis=0) if partners else np.zeros(N)
                extra = np.minimum(gap, (cap[s] - ship[s]) * backup_ramp(partners_down))
                ship[s] += extra
                gap -= extra
            for s in active:
                qty = ship[s]
                lt, rejected = lt_all[:, s_idx[s]], rejected_all[:, s_idx[s]]
                arrive_all[m][rows, t + lt] += qty
                arrive_ok[m][rows, t + lt] += np.where(rejected, 0.0, qty)
                on_order[m] += qty

        remaining = np.maximum(remaining - 1, 0)
        fg_on_hand[:, t] = on_hand["finished_goods"]
        inv_value[:, t] = sum(on_hand[b] * values[b] for b in BUFFERS)
        p_down[t] = down.mean(axis=0)
        p_low[t] = [(on_hand[b] < d_bar).mean() for b in BUFFERS]

    lost[:, -1] += backlog  # patients still waiting at the end of the year are counted as lost
    total_demand = demand.sum(axis=1)
    units_short, units_lost = short.sum(axis=1), lost.sum(axis=1)
    weekly_fill = 1 - short / demand
    return {
        "scenario": scenario,
        "demand": demand,
        "short": short,
        "weekly_fill": weekly_fill,
        "fill_rate": 1 - units_short / total_demand,
        "units_short": units_short,
        "units_lost": units_lost,
        "units_late": units_short - units_lost,
        "stockout_weeks": (short > 0.5).sum(axis=1),
        "min_weekly_fill": weekly_fill.min(axis=1),
        **{f"weeks_below_{int(x * 100)}": (weekly_fill < x).mean(axis=1) for x in SERVICE_TARGETS},
        "patient_weeks_lost": units_lost * net.PATIENT_WEEKS_PER_PACK,
        "revenue_lost": units_lost * net.PACK_PRICE_USD,
        "weeks_of_cover": fg_on_hand / d_bar,
        "inventory_value": inv_value.mean(axis=1),
        "disrupted_weeks": pd.DataFrame(disrupted_weeks, columns=sups),
        "site_down": pd.DataFrame(site_down.astype(float), columns=site_ids),
        # Week by week across runs, for the simulator's map: P(supplier down), P(buffer below one
        # week of demand) and P(a distribution-center stockout that week).
        "p_down": pd.DataFrame(p_down, columns=sups),
        "p_low": pd.DataFrame(p_low, columns=BUFFERS),
        "p_stockout_week": (short > 0.5).mean(axis=0),
    }


def summarize(result):
    """Headline risk metrics for one simulation result, with the Monte Carlo standard error of
    the mean fill rate (how far the estimate could move with more runs)."""
    loss = result["revenue_lost"]
    var95 = float(np.quantile(loss, 0.95))
    tail = loss[loss >= var95]
    fill = result["fill_rate"]
    return {
        "scenario": result["scenario"].name,
        "fill_rate_mean": float(fill.mean()),
        "fill_rate_se": float(fill.std(ddof=1) / np.sqrt(len(fill))),
        "fill_rate_p5": float(np.quantile(fill, 0.05)),
        "min_weekly_fill_mean": float(result["min_weekly_fill"].mean()),
        "weeks_below_95": float(result["weeks_below_95"].mean()),
        "weeks_below_99": float(result["weeks_below_99"].mean()),
        "p_any_stockout": float((result["stockout_weeks"] > 0).mean()),
        "stockout_weeks_mean": float(result["stockout_weeks"].mean()),
        "units_short_mean": float(result["units_short"].mean()),
        "units_late_mean": float(result["units_late"].mean()),
        "units_lost_mean": float(result["units_lost"].mean()),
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


def safety_stock_sweep(inputs, levels=range(2, 9), n_runs=2000, seed=0):
    """Risk against inventory held as finished-goods safety stock goes from 2 to 8 weeks."""
    base = float(inputs.policy.loc["finished_goods", "safety_stock_wk"])
    rows = []
    for wk in levels:
        r = simulate(inputs, Scenario(f"{wk} weeks", extra_fg_ss_wk=wk - base), n_runs, seed)
        rows.append({"safety_stock_wk": wk, **summarize(r)})
    return pd.DataFrame(rows)


def stress_test(inputs, scenario=SCENARIOS[0], supplier=STRESS_SUPPLIER, start=STRESS_START_WK,
                weeks=STRESS_WEEKS, n_runs=2000, seed=0):
    """A forced outage at `supplier` for `weeks` from week `start`, on top of normal random risk.

    Reports, across runs, the chance it causes a shortage, the weeks from the outage starting to
    the first shortage (time to impact) and to the last shortage week it causes (time to
    recover), compared with the same runs without the forced outage."""
    sc = stress_scenario(supplier, start, weeks, scenario)
    hit = simulate(inputs, sc, n_runs, seed)
    ref = simulate(inputs, scenario, n_runs, seed)
    extra = hit["short"] - ref["short"]  # shortage the outage caused, run by run and week by week
    caused = extra > 0.5
    any_caused = caused.any(axis=1)
    first = np.where(any_caused, caused.argmax(axis=1), -1)
    last = np.where(any_caused, caused.shape[1] - 1 - caused[:, ::-1].argmax(axis=1), -1)
    return {
        "scenario": sc,
        "result": hit,
        "reference": ref,
        "p_shortage": float(any_caused.mean()),
        "time_to_impact_wk": float(np.median(first[any_caused] - start)) if any_caused.any() else np.nan,
        "time_to_recover_wk": float(np.median(last[any_caused] + 1 - start)) if any_caused.any() else np.nan,
        "extra_units_lost_mean": float((hit["units_lost"] - ref["units_lost"]).mean()),
        "extra_revenue_lost_mean": float((hit["revenue_lost"] - ref["revenue_lost"]).mean()),
        "weekly_fill_hit": hit["weekly_fill"].mean(axis=0),
        "weekly_fill_ref": ref["weekly_fill"].mean(axis=0),
    }


# --- Validation -----------------------------------------------------------------------------
def validate(inputs, ground_truth, n_runs=1000, seed=0):
    """Checks of the simulation against the ground truth and against what the inventory policy
    implies (the base-model check of Schmitt & Singh, 2009). One row per check."""
    import dataclasses

    rows = []
    lt = inputs.lead_time
    errs = []
    for lane, truth in ground_truth["lead_time_wk"].items():
        src = lane.split("->")[0]
        if src in lt.index:
            errs.append(abs(np.exp(lt.loc[src, "mu"] + lt.loc[src, "sigma"] ** 2 / 2) / truth["mean"] - 1))
    rows.append(("Lead times fitted from shipments", f"worst lane off by {max(errs):.1%}", "within 10% of the true means",
                 max(errs) < 0.10))

    d, truth = inputs.demand, ground_truth["demand"]
    t = d["future_weeks"]
    true_mean = (truth["base_per_week"] * (1 + truth["trend_per_year"]) ** (t / 52)
                 * (1 + truth["season_amplitude"] * np.sin(2 * np.pi * t / 52)))
    dev = float(np.abs(d["mean"] / true_mean - 1).max())
    rows.append(("Demand forecast vs. true demand model", f"worst week off by {dev:.1%}", "within 5%", dev < 0.05))

    clean = dataclasses.replace(inputs, p_quality=inputs.p_quality * 0)
    r0 = simulate(clean, Scenario("No disruptions", disruption_mult=0), n_runs, seed)
    fill0 = float(r0["fill_rate"].mean())
    rows.append(("No disruptions or rejected lots", f"fill rate {fill0:.2%}", "100% of demand served", fill0 > 0.999))

    pol = inputs.policy.loc["finished_goods"]
    expected = float(pol["safety_stock_wk"] + pol["review_period_wk"])
    cover = float(r0["weeks_of_cover"].mean())
    rows.append(("Average finished-goods cover, no disruptions", f"{cover:.2f} weeks",
                 f"{expected:.0f} weeks (safety stock + review period), within 10%", abs(cover / expected - 1) < 0.10))

    low = summarize(simulate(inputs, Scenario("Half the disruptions", disruption_mult=0.5), n_runs, seed))
    high = summarize(simulate(inputs, Scenario("Double the disruptions", disruption_mult=2.0), n_runs, seed))
    rows.append(("More disruption, worse service", f"fill rate {low['fill_rate_mean']:.1%} → {high['fill_rate_mean']:.1%}",
                 "falls when disruptions double", high["fill_rate_mean"] < low["fill_rate_mean"]))

    small = summarize(simulate(inputs, SCENARIOS[0], n_runs // 4, seed))
    big = summarize(simulate(inputs, SCENARIOS[0], n_runs * 4, seed + 1))
    rows.append(("Enough runs (convergence)",
                 f"fill rate {small['fill_rate_mean']:.2%} ({n_runs // 4:,} runs) vs {big['fill_rate_mean']:.2%} "
                 f"({n_runs * 4:,}); standard error {big['fill_rate_se']:.2%}",
                 "estimates agree within 3 standard errors",
                 abs(small["fill_rate_mean"] - big["fill_rate_mean"]) < 3 * np.hypot(small["fill_rate_se"], big["fill_rate_se"])))
    return pd.DataFrame(rows, columns=["check", "result", "expected", "passed"])
