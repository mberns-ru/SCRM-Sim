"""Bayesian network of how supplier risk drivers cascade into delivery failures and shortages.

The structure (DAG, risk/network.py BN_EDGES) is fixed from domain knowledge; the conditional
probability tables (CPTs) are learned from `supplier_weekly.csv`:
  * the two driver -> event nodes (supply_disruption, quality_failure) are fitted as noisy-OR
    CPTs by maximum likelihood: one trigger probability per driver state plus a leak, so rare
    combinations of drivers are still estimated sensibly and each number can be read on its own
  * the remaining nodes use ordinary tables with a light BDeu prior

The analyses follow Lawrence et al. (2020):
  * forward (prognostic) reasoning: P(outcome | evidence) for any combination of drivers
  * backward (diagnostic) reasoning: how each driver's probability changes once an outcome is seen
  * sensitivity (tornado): how far P(event) moves as each driver swings from best to worst state
  * hand-off: each supplier's weekly P(disruption starts) and P(lot rejected) for the next 52
    weeks, which the Monte Carlo uses; overrides give base vs. pessimistic scenarios
Validation: learned CPTs against ground_truth.json, and a held-out year scored with the Brier
score and a calibration table.
"""

import html
import warnings
from itertools import product

import numpy as np
import pandas as pd

# pgmpy imports its own deprecated modules internally; the warning is not about our code.
warnings.filterwarnings("ignore", message=r".*deprecated and will be removed.*", category=FutureWarning)

from pgmpy.factors.discrete import TabularCPD  # noqa: E402
from pgmpy.inference import VariableElimination  # noqa: E402
from pgmpy.models import DiscreteBayesianNetwork  # noqa: E402
from pgmpy.parameter_estimator import DiscreteBayesianEstimator  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from risk import network as net  # noqa: E402
from risk.markov import transition_matrix  # noqa: E402,F401  (re-exported: bn.transition_matrix)

NOISY_OR = ["supply_disruption", "quality_failure"]
OUTCOMES = ["supply_disruption", "quality_failure", "late_short_delivery", "downstream_stockout"]
ROOTS = [v for v in net.BN_STATES if not any(child == v for _, child in net.BN_EDGES)]
RISK_DRIVERS = ["geopolitical_risk", "natural_hazard", "regulatory_risk", "financial_stress", "quality_audit",
                "capacity_util"]
# Drivers whose future state the hand-off forecasts with a Markov chain fitted to the supplier's
# own history. natural_hazard is seasonal instead (share of hazard weeks in that calendar month).
FORECAST_DRIVERS = ["geopolitical_risk", "regulatory_risk", "financial_stress", "quality_audit", "capacity_util"]
HOLDOUT_WEEKS = 52


def bn_parents(var):
    return [a for a, b in net.BN_EDGES if b == var]


# --- Fitting ------------------------------------------------------------------------
def fit_noisy_or(data, child):
    """Maximum-likelihood noisy-OR: P(yes) = 1 - (1 - leak) * prod(1 - q_driver).

    Each parent's first state is its baseline and contributes nothing; every other state
    gets its own trigger probability q. Returns {"leak": q0, (parent, state): q, ...}.
    """
    terms = [(p, s) for p in bn_parents(child) for s in net.BN_STATES[p][1:]]
    X = np.column_stack([data[p].to_numpy() == s for p, s in terms]).astype(float)
    y = (data[child].to_numpy() == "yes").astype(float)

    def nll(z):
        q = 1 / (1 + np.exp(-z))
        log_no = np.log1p(-q[0]) + X @ np.log1p(-q[1:])
        p_yes = np.clip(-np.expm1(log_no), 1e-12, 1)
        return -(y * np.log(p_yes) + (1 - y) * log_no).sum()

    z0 = np.full(len(terms) + 1, -3.0)
    res = minimize(nll, z0, method="L-BFGS-B", bounds=[(-12, 6)] * len(z0))
    q = 1 / (1 + np.exp(-res.x))
    return {"leak": float(q[0]), **{t: float(v) for t, v in zip(terms, q[1:])}}


def noisy_or_p(params, evidence):
    q = 1 - params["leak"]
    for key, v in params.items():
        if key != "leak" and evidence[key[0]] == key[1]:
            q *= 1 - v
    return 1 - q


def noisy_or_cpd(child, params):
    pars = bn_parents(child)
    p_yes = [noisy_or_p(params, dict(zip(pars, cfg))) for cfg in product(*(net.BN_STATES[p] for p in pars))]
    return TabularCPD(
        child,
        2,
        [[1 - p for p in p_yes], p_yes],
        evidence=pars,
        evidence_card=[len(net.BN_STATES[p]) for p in pars],
        state_names={v: net.BN_STATES[v] for v in [child, *pars]},
    )


def fit(supplier_weekly, equivalent_sample_size=5):
    """Fit all CPTs. Returns (model, noisy_or_params)."""
    data = supplier_weekly[list(net.BN_STATES)]
    model = DiscreteBayesianNetwork(net.BN_EDGES)
    model.fit(
        data,
        estimator=DiscreteBayesianEstimator(
            state_names=net.BN_STATES, prior_type="BDeu", equivalent_sample_size=equivalent_sample_size
        ),
    )
    params = {}
    for child in NOISY_OR:
        params[child] = fit_noisy_or(data, child)
        model.remove_cpds(model.get_cpds(child))
        model.add_cpds(noisy_or_cpd(child, params[child]))
    model.check_model()
    return model, params


def noisy_or_table(params, ground_truth=None):
    """Each driver's stand-alone weekly chance of triggering the event, with the true value
    when the ground truth is given."""
    true = _true_triggers(ground_truth) if ground_truth else {}
    rows = []
    for child, ps in params.items():
        for key, q in ps.items():
            driver = "Background (no driver active)" if key == "leak" else f"{net.BN_LABELS[key[0]]} = {key[1]}"
            rows.append({"event": net.BN_LABELS[child], "driver": driver, "p_trigger_per_week": q,
                         "true_p_trigger": true.get((child, key), np.nan)})
    return pd.DataFrame(rows)


def _true_triggers(ground_truth):
    """Recover the true noisy-OR trigger probabilities from the true CPT: with every other parent
    at its baseline, P(yes | one driver active) = 1 - (1 - leak)(1 - q)."""
    out = {}
    for child in NOISY_OR:
        pars = bn_parents(child)
        truth = {frozenset(k.split(",")): v for k, v in ground_truth["cpts_p_yes"][child].items()}
        base = {p: net.BN_STATES[p][0] for p in pars}
        key = lambda ev: frozenset(f"{p}={ev[p]}" for p in pars)  # noqa: E731
        leak = truth[key(base)]
        out[(child, "leak")] = leak
        for p in pars:
            for s in net.BN_STATES[p][1:]:
                out[(child, (p, s))] = 1 - (1 - truth[key({**base, p: s})]) / (1 - leak)
    return out


# --- Queries ------------------------------------------------------------------------
def marginal(model, target, evidence=None, inference=None):
    """Distribution of `target` given evidence (state names), as {state: probability}."""
    inference = inference or VariableElimination(model)
    factor = inference.query([target], evidence=evidence or None, show_progress=False)
    return dict(zip(factor.state_names[target], map(float, factor.values)))


def p_yes(model, target, evidence=None, inference=None):
    return marginal(model, target, evidence, inference)["yes"]


def cpd_p_yes(model, var, **parent_states):
    return float(model.get_cpds(var).get_value(**{var: "yes"}, **parent_states))


def cpt_table(model, var, supplier_weekly=None):
    """CPT of `var`: one row per parent configuration with P(yes) and, if data is given,
    the number of training rows in that configuration."""
    pars = bn_parents(var)
    rows = []
    for config in product(*(net.BN_STATES[p] for p in pars)):
        ev = dict(zip(pars, config))
        row = {**ev, "p_yes": cpd_p_yes(model, var, **ev)}
        if supplier_weekly is not None:
            mask = np.ones(len(supplier_weekly), dtype=bool)
            for p, s in ev.items():
                mask &= supplier_weekly[p].to_numpy() == s
            row["n_rows"] = int(mask.sum())
        rows.append(row)
    return pd.DataFrame(rows)


def compare_to_truth(model, supplier_weekly, ground_truth):
    """Fitted vs. true P(yes) for every non-root CPT entry."""
    frames = []
    for var, truth in ground_truth["cpts_p_yes"].items():
        pars = bn_parents(var)
        table = cpt_table(model, var, supplier_weekly)
        truth = {frozenset(k.split(",")): v for k, v in truth.items()}  # parent order does not matter
        table["true_p_yes"] = [truth[frozenset(f"{p}={r[p]}" for p in pars)] for _, r in table.iterrows()]
        table["condition"] = [", ".join(f"{net.BN_LABELS[p]} = {r[p]}" for p in pars) for _, r in table.iterrows()]
        table.insert(0, "variable", var)
        frames.append(table[["variable", "condition", "n_rows", "p_yes", "true_p_yes"]])
    out = pd.concat(frames, ignore_index=True)
    out["abs_error"] = (out["p_yes"] - out["true_p_yes"]).abs()
    return out


def diagnose(model, outcome="downstream_stockout", evidence=None):
    """Backward reasoning: how each driver's probability changes once `outcome` is observed.

    For the non-baseline states of every root driver and intermediate event, returns
    P(state), P(state | outcome = yes) and their ratio (lift).
    """
    inference = VariableElimination(model)
    evidence = dict(evidence or {})
    rows = []
    for var in ROOTS + ["supply_disruption", "quality_failure", "late_short_delivery"]:
        if var in evidence or var == outcome:
            continue
        prior = marginal(model, var, evidence, inference)
        post = marginal(model, var, {**evidence, outcome: "yes"}, inference)
        for state in net.BN_STATES[var][1:]:
            rows.append(
                {
                    "variable": var,
                    "driver": f"{net.BN_LABELS[var]} = {state}",
                    "category": net.BN_CATEGORY[var],
                    "prior": prior[state],
                    "posterior": post[state],
                    "lift": post[state] / prior[state] if prior[state] > 0 else np.nan,
                }
            )
    return pd.DataFrame(rows).sort_values("lift", ascending=False, ignore_index=True)


def sensitivity(model, target="supply_disruption", evidence=None, drivers=None):
    """Tornado analysis: P(target = yes) with each driver set to each of its states (others as
    in `evidence`, or averaged over when unknown). Returns one row per driver with the lowest
    and highest probability and the swing between them, largest swing first. By default the
    drivers are the target's own risk-driver parents, or every risk driver for later outcomes."""
    if drivers is None:
        drivers = [p for p in bn_parents(target) if p in RISK_DRIVERS] or RISK_DRIVERS
    inference = VariableElimination(model)
    evidence = dict(evidence or {})
    base = p_yes(model, target, evidence, inference)
    rows = []
    for var in drivers:
        if var in evidence:
            continue
        ps = {s: p_yes(model, target, {**evidence, var: s}, inference) for s in net.BN_STATES[var]}
        lo, hi = min(ps, key=ps.get), max(ps, key=ps.get)
        rows.append({"variable": var, "driver": net.BN_LABELS[var], "low_state": lo, "high_state": hi,
                     "p_low": ps[lo], "p_high": ps[hi], "swing": ps[hi] - ps[lo], "p_base": base})
    return pd.DataFrame(rows).sort_values("swing", ascending=False, ignore_index=True)


# --- Validation on a held-out year ----------------------------------------------------
def holdout_forecast(supplier_weekly, target="supply_disruption", holdout_weeks=HOLDOUT_WEEKS):
    """Fit on all but the last `holdout_weeks` of history, then predict P(target) in each held-out
    supplier-week from its observed parents. Returns the held-out rows with `p` and `y`."""
    split = supplier_weekly["week"].max() - holdout_weeks + 1
    train, test = supplier_weekly[supplier_weekly["week"] < split], supplier_weekly[supplier_weekly["week"] >= split]
    model, _ = fit(train)
    pars = bn_parents(target)
    table = cpt_table(model, target).set_index(pars)["p_yes"]
    p = table.loc[list(map(tuple, test[pars].to_numpy()))].to_numpy() if len(pars) > 1 else table.loc[test[pars[0]]].to_numpy()
    return test.assign(p=p, y=test[target].eq("yes").astype(int), base_rate=train[target].eq("yes").mean())


def brier_scores(pred):
    """Brier score of the network's forecasts, of a constant forecast at the training base rate,
    and the skill score 1 - BS / BS_base (above 0 beats the base rate)."""
    bs = float(((pred["p"] - pred["y"]) ** 2).mean())
    bs_base = float(((pred["base_rate"] - pred["y"]) ** 2).mean())
    return {"brier": bs, "brier_base_rate": bs_base, "skill": 1 - bs / bs_base if bs_base > 0 else np.nan,
            "n": len(pred), "events": int(pred["y"].sum())}


def calibration(pred, bins=(0, 0.02, 0.04, 0.08, 1.0)):
    """Mean predicted vs. observed rate, by bin of predicted probability."""
    b = pd.cut(pred["p"], bins, include_lowest=True)
    out = pred.groupby(b, observed=True).agg(predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size"),
                                             events=("y", "sum"))
    out.index = out.index.astype(str)
    return out.reset_index(names="bin")


def calibration_by_supplier(pred):
    return pred.groupby("supplier_id").agg(predicted=("p", "sum"), observed=("y", "sum")).reset_index()


# --- Hand-off to the Monte Carlo ----------------------------------------------------
def driver_forecast(supplier_weekly, supplier, driver, horizon, fixed_state=None):
    """P(driver state) for each of the next `horizon` weeks, shape (horizon, n_states).

    Starts from the supplier's latest state and follows a Markov chain fitted to its own
    history, so unusual states drift back toward the supplier's normal. A `fixed_state` holds
    the driver in that state for the whole horizon (a what-if or pessimistic scenario).
    """
    states = net.BN_STATES[driver]
    if fixed_state is not None:
        out = np.zeros((horizon, len(states)))
        out[:, states.index(fixed_state)] = 1
        return out
    own = supplier_weekly[supplier_weekly["supplier_id"] == supplier].sort_values("week")
    P = transition_matrix([own[driver]], states)
    dist = np.zeros(len(states))
    dist[states.index(own[driver].iloc[-1])] = 1
    out = np.empty((horizon, len(states)))
    for k in range(horizon):
        dist = dist @ P
        out[k] = dist
    return out


def hazard_by_month(supplier_weekly):
    """Share of weeks with a natural hazard, per supplier and calendar month."""
    df = supplier_weekly.assign(
        month=pd.to_datetime(supplier_weekly["week_start"]).dt.month,
        h=supplier_weekly["natural_hazard"].eq("yes"),
    )
    return df.groupby(["supplier_id", "month"])["h"].mean().unstack(fill_value=0.0).reindex(columns=range(1, 13), fill_value=0.0)


def current_state(supplier_weekly):
    """Each supplier's risk drivers in the latest week of history."""
    last = supplier_weekly[supplier_weekly["week"] == supplier_weekly["week"].max()]
    return last.set_index("supplier_id")[["region", *FORECAST_DRIVERS, "dual_sourced", "visibility"]]


def worst_state(driver):
    return net.BN_STATES[driver][-1]


def pessimistic_overrides(suppliers=None):
    """Every forecast driver and natural hazard held at its worst state for the given suppliers."""
    return {s: {d: worst_state(d) for d in [*FORECAST_DRIVERS, "natural_hazard"]} for s in (suppliers or net.SUPPLIERS)}


def _cpt_array(model, var):
    pars = bn_parents(var)
    s = net.BN_STATES
    vals = [cpd_p_yes(model, var, **dict(zip(pars, cfg))) for cfg in product(*(s[p] for p in pars))]
    return np.array(vals).reshape([len(s[p]) for p in pars]), pars


def handoff(model, supplier_weekly, horizon_start, horizon=52, overrides=None):
    """Weekly P(disruption starts) and P(quality failure) per supplier for the forecast horizon.

    For each week, the BN's CPTs are averaged over the forecast distribution of each driver
    (Markov chains from history, seasonal hazard from that calendar month's history).
    `overrides` maps supplier_id -> {driver: state}, holding those drivers fixed all year.

    Returns (p_disruption, p_quality, summary): two [supplier x week] DataFrames and one
    summary row per supplier.
    """
    overrides = overrides or {}
    state = current_state(supplier_weekly)
    months = pd.date_range(horizon_start, periods=horizon, freq="7D").month.to_numpy()
    haz = hazard_by_month(supplier_weekly)

    d_cpt, d_pars = _cpt_array(model, "supply_disruption")
    q_cpt, q_pars = _cpt_array(model, "quality_failure")
    assert d_pars == ["geopolitical_risk", "natural_hazard", "financial_stress", "regulatory_risk"]
    assert q_pars == ["quality_audit", "capacity_util", "regulatory_risk"]

    p_d, p_q, summary = {}, {}, []
    for sup in net.SUPPLIERS:
        ov = overrides.get(sup, {})
        f = {d: driver_forecast(supplier_weekly, sup, d, horizon, ov.get(d)) for d in FORECAST_DRIVERS}
        h_yes = haz.loc[sup].to_numpy()[months - 1]
        if "natural_hazard" in ov:
            h_yes = np.full(horizon, 1.0 if ov["natural_hazard"] == "yes" else 0.0)
        h = np.column_stack([1 - h_yes, h_yes])
        p_d[sup] = np.einsum("ghfr,tg,th,tf,tr->t", d_cpt, f["geopolitical_risk"], h, f["financial_stress"],
                             f["regulatory_risk"])
        p_q[sup] = np.einsum("aur,ta,tu,tr->t", q_cpt, f["quality_audit"], f["capacity_util"], f["regulatory_risk"])
        current = {d: ov.get(d, state.loc[sup, d]) for d in FORECAST_DRIVERS}
        summary.append(
            {
                "supplier_id": sup,
                "region": state.loc[sup, "region"],
                **current,
                "dual_sourced": state.loc[sup, "dual_sourced"],
                "visibility": state.loc[sup, "visibility"],
                "p_disruption_wk_avg": float(p_d[sup].mean()),
                "p_disruption_year": float(1 - np.prod(1 - p_d[sup])),
                "p_quality_failure_avg": float(p_q[sup].mean()),
            }
        )
    return pd.DataFrame(p_d).T, pd.DataFrame(p_q).T, pd.DataFrame(summary)


def _ancestors(var):
    out, stack = set(), list(bn_parents(var))
    while stack:
        p = stack.pop()
        if p not in out:
            out.add(p)
            stack.extend(bn_parents(p))
    return out


def evidence_effects(model, evidence=None):
    """What the evidence does to each event node and along each link of the DAG.

    Returns (nodes, edges). `nodes` maps every non-root variable to (P(yes | evidence),
    P(yes) with no evidence). `edges` maps each (parent, child) link to the change in
    P(child = yes), in probability units, that flows along that link:
      - from a root driver: P(child | e) - P(child | e without that driver's evidence)
        (zero when the driver is unknown);
      - from an intermediate event a: the first-order effect
        [P(a | e) - P(a | e without a's upstream evidence)] x [P(child | a=yes, e) - P(child | a=no, e)].
    """
    evidence = dict(evidence or {})
    inference = VariableElimination(model)
    p = lambda var, ev: p_yes(model, var, ev, inference)  # noqa: E731
    nodes = {v: (p(v, evidence), p(v, {})) for v in net.BN_STATES if v not in ROOTS}
    edges = {}
    for a, b in net.BN_EDGES:
        if a in ROOTS:
            if a not in evidence:
                edges[(a, b)] = 0.0
                continue
            without = {k: s for k, s in evidence.items() if k != a}
            edges[(a, b)] = nodes[b][0] - p(b, without)
        else:
            upstream = _ancestors(a)
            shift = nodes[a][0] - p(a, {k: s for k, s in evidence.items() if k not in upstream})
            slope = p(b, {**evidence, a: "yes"}) - p(b, {**evidence, a: "no"})
            edges[(a, b)] = shift * slope
    return nodes, edges


UP, DOWN, FLAT = "#B3261E", "#1E7A46", "#222222"  # risk up (red), risk down (green), no change (black)


def _change_color(delta_pp):
    r = round(delta_pp, 1)
    return UP if r > 0 else DOWN if r < 0 else FLAT


def to_dot(highlight=None, effects=None):
    """Graphviz DOT source for the DAG, colored by Wang & Jie category.

    `highlight` is the evidence ({var: state}); those nodes get a dark border and their state.
    `effects` is the output of `evidence_effects`: event nodes then show P(yes) and its change
    vs. no evidence, and each link is labeled (also with no evidence, so the layout stays put) with the change it carries (red: risk up, green:
    risk down, black: no change).
    """
    colors = {"External": "#DCEAF3", "Internal": "#F3E7C4", "Mitigation": "#DDEFE2", "Outcome": "#F6DCD2"}
    highlight = highlight or {}
    nodes, edges = effects if effects else ({}, {})
    lines = [
        "digraph BN {",
        '  rankdir=LR; bgcolor="transparent"; nodesep=0.25; ranksep=0.9;',
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#8A938E"];',
        '  edge [color="#8A938E", fontname="Helvetica", fontsize=10];',
    ]
    for var in net.BN_STATES:
        fill = colors[net.BN_CATEGORY[var].split(":")[0]]
        pen = ', penwidth=2.5, color="#1B3A2F"' if var in highlight else ""
        name = html.escape(net.BN_LABELS[var])
        if var in highlight:
            label = f"<{name}<BR/><B>= {html.escape(str(highlight[var]))}</B>>"
        elif var in nodes:
            p, p0 = nodes[var]
            d = (p - p0) * 100
            c = _change_color(d)
            label = f'<{name}<BR/><B>{p:.1%}</B> <FONT COLOR="{c}">({"0.0" if c == FLAT else f"{d:+.1f}"} pp)</FONT>>'
        else:
            label = f'"{name}"'
        lines.append(f"  {var} [label={label}, fillcolor=\"{fill}\"{pen}];")
    for a, b in net.BN_EDGES:
        if (a, b) in edges:
            d = edges[(a, b)] * 100
            c = _change_color(d)
            text = "0.0 pp" if c == FLAT else f"{d:+.1f} pp"
            width = 1.0 if c == FLAT else 2.0
            lines.append(f'  {a} -> {b} [label=" {text} ", color="{c}", fontcolor="{c}", penwidth={width}];')
        else:
            lines.append(f"  {a} -> {b};")
    lines.append("}")
    return "\n".join(lines)
