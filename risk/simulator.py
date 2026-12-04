"""Scenario simulator: what-if threats, stackable mitigations and a recommendation rule, on top of the
Bayesian network hand-off and the Monte Carlo simulation.

A threat changes the inputs: it holds Bayesian-network drivers in a state for the whole year (which
raises the weekly disruption probabilities the hand-off passes on), forces an outage, or both. A plan
is the set of mitigations applied so far; mitigations combine, since each one changes a different
field of monte_carlo.Scenario. The recommendation is the mitigation that, added to the current plan,
lowers the expected cost of the year the most, where

    expected cost = expected revenue lost to shortages + carrying cost of the inventory held

and it is only recommended if it clears both MIN_GAIN_USD and MIN_GAIN_SHARE of the current
expected cost, so the simulator stops recommending once the next step no longer pays off.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from risk import bayes_net as bn
from risk import monte_carlo as mc
from risk import network as net

# Assumptions (stated on the page).
HOLDING_COST_RATE = 0.20  # yearly cost of holding inventory, share of its value (capital, storage, expiry)
MIN_GAIN_USD = 100_000  # a recommendation must save at least this much expected cost a year ...
MIN_GAIN_SHARE = 0.05  # ... and at least this share of the current plan's expected cost
SIM_RUNS = 4000  # simulated years per plan (the page, the summary and the reference all use this)


@dataclass(frozen=True)
class Threat:
    key: str
    name: str
    description: str
    overrides: tuple = ()  # (supplier, BN driver, state) held for the whole year
    outages: tuple = ()  # ((node, start week, weeks), ...) forced down on top of random risk; node: supplier or site
    icon: str = ":material/warning:"

    def override_dict(self) -> dict:
        out: dict = {}
        for sup, driver, state in self.overrides:
            out.setdefault(sup, {})[driver] = state
        return out


THREATS = [
    Threat(
        "expected", "Expected year",
        "No shock: every supplier's risk drivers follow the Markov chains fitted to its own history, so this "
        "is the Bayesian network's forecast of a normal year.",
        icon=":material/calendar_month:",
    ),
    Threat(
        "china_escalation", "China geopolitical escalation",
        "Geopolitical risk for the key intermediate supplier in Shanghai (SUP_INT) is held at high all year, "
        "as in a trade-policy or regional escalation. The Bayesian network raises its weekly chance of a "
        "disruption accordingly.",
        overrides=(("SUP_INT", "geopolitical_risk", "high"),),
        icon=":material/public:",
    ),
    Threat(
        "shanghai_lockdown", "Shanghai lockdown (16 weeks)",
        "SUP_INT cannot ship for 16 weeks from mid-February, as in a port closure or city lockdown, on top "
        "of the normal random risk at every supplier.",
        outages=(("SUP_INT", 6, 16),),
        icon=":material/block:",
    ),
    Threat(
        "fda_hold", "FDA import alerts in India and China",
        "Regulatory risk is held at high all year for the suppliers in India (SUP_API_A) and China (SUP_INT), "
        "as in a wave of Import Alert 66-40 listings: more import holds and more rejected lots.",
        overrides=(("SUP_API_A", "regulatory_risk", "high"), ("SUP_INT", "regulatory_risk", "high")),
        icon=":material/gavel:",
    ),
    Threat(
        "excipient_failure", "Excipient supply failure (10 weeks)",
        "A shortage of the excipient's raw material stops excipient supply for 10 weeks from April, at the "
        "Kraków supplier (SUP_EXC) and at its second source alike (a common cause, so dual sourcing the "
        "excipient does not help; the second source is outside the modelled network). This tests the "
        "mitigations that are not about the intermediate.",
        outages=(("SUP_EXC", 14, 10),),
        icon=":material/factory:",
    ),
    Threat(
        "perfect_storm", "Perfect storm",
        "Every risk driver at every supplier is held at its worst state all year: high geopolitical and "
        "regulatory risk, financial stress, failed audits, high capacity use and an active natural hazard.",
        overrides=tuple(
            (s, d, state) for s, drivers in bn.pessimistic_overrides().items() for d, state in drivers.items()
        ),
        icon=":material/thunderstorm:",
    ),
]


@dataclass(frozen=True)
class Mitigation:
    name: str
    description: str
    params: dict = field(default_factory=dict)
    icon: str = ":material/shield:"


MITIGATIONS = {
    m.name: m
    for m in [
        Mitigation(
            "Dual-source intermediate",
            "Qualify the EU backup (SUP_INT_B) and order 30% of the intermediate from it. If one source goes "
            f"down, the other ships extra after {mc.BACKUP_START_WK} weeks and ramps up over "
            f"{mc.BACKUP_RAMP_WK} more.",
            {"backup_share": 0.3},
            ":material/alt_route:",
        ),
        Mitigation(
            "+4 weeks safety stock",
            "Hold 8 instead of 4 weeks of finished goods at the distribution centers.",
            {"extra_fg_ss_wk": 4.0},
            ":material/inventory_2:",
        ),
        Mitigation(
            "Visibility for all suppliers",
            "Every supplier joins the data-sharing program, so disruptions are spotted and worked around "
            "sooner (the duration effect estimated from history).",
            {"visibility_all": True},
            ":material/visibility:",
        ),
    ]
}


THREAT_BY_KEY = {t.key: t for t in THREATS}


def plan_scenario(threat: Threat, applied=()) -> mc.Scenario:
    """The Monte Carlo scenario for a threat with the given mitigations applied (in any order)."""
    params: dict = {}
    for name in applied:
        params.update(MITIGATIONS[name].params)
    return mc.Scenario(" + ".join(applied) or "No mitigation", outages=threat.outages, **params)


CUSTOM_KEY = "custom"


def custom_threat(overrides: dict | None = None, outages=()) -> Threat:
    """A threat built from the page's manual controls: `overrides` maps supplier -> {driver: state}
    (drivers left out follow their forecast), `outages` lists (node, start week, weeks)."""
    overrides = overrides or {}
    ov = tuple(sorted((s, d, v) for s, drivers in overrides.items() for d, v in drivers.items()))
    parts = [f"{s}: " + ", ".join(f"{net.BN_LABELS[d].lower()} {v}" for _, d, v in ov if _ == s)
             for s in dict.fromkeys(s for s, _, _ in ov)]
    parts += [f"{node} down weeks {start + 1}–{start + weeks}" for node, start, weeks in outages]
    description = ("; ".join(parts) + ".") if parts else "Nothing set yet: every driver follows its forecast."
    return Threat(CUSTOM_KEY, "Custom scenario", description, overrides=ov, outages=tuple(outages),
                  icon=":material/tune:")


def expected_cost(summary: dict) -> float:
    """Expected yearly cost of a plan: revenue lost to shortages plus inventory carrying cost."""
    return summary["revenue_at_risk_mean"] + HOLDING_COST_RATE * summary["inventory_value_mean"]


@dataclass
class Recommendation:
    name: str | None  # None when no remaining mitigation clears the thresholds
    options: pd.DataFrame  # one row per remaining mitigation, best first
    current_cost: float


def recommend(current: dict, candidates: dict[str, dict]) -> Recommendation:
    """Rank the remaining mitigations by how much each lowers the expected cost of the current plan.
    `current` and the values of `candidates` are monte_carlo.summarize() dicts."""
    base = expected_cost(current)
    rows = []
    for name, s in candidates.items():
        rows.append(
            {
                "mitigation": name,
                "saving": base - expected_cost(s),
                "lost_revenue_change": s["revenue_at_risk_mean"] - current["revenue_at_risk_mean"],
                "carrying_cost_change": HOLDING_COST_RATE * (s["inventory_value_mean"] - current["inventory_value_mean"]),
                "fill_rate": s["fill_rate_mean"],
                "p_any_stockout": s["p_any_stockout"],
                "patient_weeks_lost": s["patient_weeks_lost_mean"],
                "cvar95": s["revenue_at_risk_cvar95"],
            }
        )
    options = pd.DataFrame(rows, columns=["mitigation", "saving", "lost_revenue_change", "carrying_cost_change",
                                          "fill_rate", "p_any_stockout", "patient_weeks_lost", "cvar95"])
    options = options.sort_values("saving", ascending=False, ignore_index=True)
    best = None
    if len(options):
        top = options.iloc[0]
        if top["saving"] >= MIN_GAIN_USD and top["saving"] >= MIN_GAIN_SHARE * base:
            best = top["mitigation"]
    return Recommendation(best, options, base)


def recommended_path(summarize_plan) -> list[str]:
    """Mitigations in the order the rule recommends them, until none clears the thresholds.
    `summarize_plan(applied)` returns the monte_carlo.summarize() dict for a list of mitigations."""
    path: list[str] = []
    while True:
        current = summarize_plan(path)
        candidates = {m: summarize_plan([*path, m]) for m in MITIGATIONS if m not in path}
        rec = recommend(current, candidates)
        if rec.name is None:
            return path
        path.append(rec.name)


# --- Weekly view for the map ---------------------------------------------------------------------
def node_trouble(result: dict) -> pd.DataFrame:
    """Chance that each node is in trouble in each week (rows = week of the horizon, columns = node):
    a supplier is down; a site is forced down or has an input buffer under one week of demand (the larger
    of its inputs' probabilities); a distribution center cannot serve all demand that week (the finished-goods pool
    is shared, so the three DCs move together)."""
    out = pd.DataFrame(index=range(len(result["p_stockout_week"])))
    for s in net.SUPPLIERS:
        out[s] = result["p_down"][s].to_numpy()
    for site, cfg in net.SITES.items():
        low = result["p_low"][cfg["inputs"]].max(axis=1).to_numpy()
        out[site] = np.maximum(low, result["site_down"][site].to_numpy())
    for dc in net.DCS:
        out[dc] = result["p_stockout_week"]
    return out


def worst_week(result: dict) -> int:
    """Week (0-based) with the highest chance of a stockout."""
    return int(np.argmax(result["p_stockout_week"]))
