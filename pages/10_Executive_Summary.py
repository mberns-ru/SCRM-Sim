"""Executive summary: the findings of the whole analysis on one page, for decision makers. Every number is
computed from the same cached model runs as the model pages, so it stays true when the data changes."""

import pandas as pd
import streamlit as st

import ui
from app_data import (
    SUPPLIER_NAMES, fitted_bn, handoff, holdout, load_ground_truth, load_tables, mc_validation, recommended_path,
    run_monte_carlo, safety_stock_sweep, simulate_plan,
)
from risk import bayes_net as bn
from risk import network as net
from risk import simulator as sim

PAGE = "pages/10_Executive_Summary.py"


def money(x: float) -> str:
    return f"${x / 1e6:,.1f}M"


# --- Findings, computed ---------------------------------------------------------------------------
sw = load_tables()["supplier_weekly"]
model, _ = fitted_bn()
bn_summary = handoff()[2].sort_values("p_disruption_year", ascending=False)
top, second = bn_summary.iloc[0], bn_summary.iloc[1]
sens = bn.sensitivity(model, "supply_disruption")
cmp = bn.compare_to_truth(model, sw, load_ground_truth())
scores = bn.brier_scores(holdout())

_, mc_summary, _ = run_monte_carlo((), 5000)
mc_summary = mc_summary.set_index("scenario")
base = mc_summary.loc["Baseline"]
mitigations = mc_summary.drop("Baseline")
best = mitigations["revenue_at_risk_mean"].idxmin()
best_row = mitigations.loc[best]
sweep = safety_stock_sweep()
match = sweep[sweep["revenue_at_risk_mean"] <= best_row["revenue_at_risk_mean"]]
checks = mc_validation()

# The recommended sequence for every preselected threat in the scenario simulator.
rows = []
for threat in sim.THREATS:
    path = recommended_path(threat)
    before, after = simulate_plan(threat, [])[1], simulate_plan(threat, path)[1]
    rows.append({"threat": threat, "path": path, "before": before, "after": after})
first_steps = [r["path"][0] for r in rows if r["path"]]
lead = max(set(first_steps), key=first_steps.count) if first_steps else None

# --- Page ---------------------------------------------------------------------------------------
ui.page_header(
    "Executive summary",
    f"What the analysis found for {net.PRODUCT} over the next 52 weeks, and what to do about it. Every number "
    "below comes from the models on the earlier pages and is recomputed when the data changes.",
)

with ui.surface("good"):
    st.markdown(
        f":material/flag: **Bottom line**  \n"
        f"{SUPPLIER_NAMES[top['supplier_id']]}, the only source of the key intermediate, is almost certain to be "
        f"disrupted at least once next year ({top['p_disruption_year']:.0%}). With today's network, "
        f"{base['p_any_stockout']:.0%} of simulated years have at least one stockout week; expected lost sales are "
        f"{money(base['revenue_at_risk_mean'])} and patients lose {base['patient_weeks_lost_mean']:,.0f} weeks of "
        f"therapy. **{best}** is the most effective single mitigation: it cuts expected lost sales to "
        f"{money(best_row['revenue_at_risk_mean'])}"
        + (f", which safety stock alone matches only at {int(match['safety_stock_wk'].iloc[0])} weeks." if len(match)
           else ", more than even 8 weeks of safety stock achieves.")
    )

ui.kpi_row(
    [
        (f"{top['supplier_id']} disrupted", f"{top['p_disruption_year']:.0%}",
         "Chance of at least one disruption in the next 52 weeks (Bayesian network forecast).", ":material/hub:"),
        ("P(any stockout)", f"{base['p_any_stockout']:.0%}",
         "Share of simulated years with at least one week of unmet demand, today's network.",
         ":material/remove_shopping_cart:"),
        ("Expected lost sales", money(base["revenue_at_risk_mean"]),
         f"Average over simulated years; in the worst 5% of years it averages {money(base['revenue_at_risk_cvar95'])} "
         "(CVaR 95%).", ":material/payments:"),
        ("With best mitigation", money(best_row["revenue_at_risk_mean"]),
         f"Expected lost sales with {best.lower()}, the most effective single mitigation, against {money(base['revenue_at_risk_mean'])} "
         "today.", ":material/shield:"),
    ]
)

# --- The three questions ---------------------------------------------------------------------------
st.subheader("Answers to the three questions", anchor=False)
answers = [
    (":material/crisis_alert:", "Who is most likely to be disrupted, and why?",
     f"**{SUPPLIER_NAMES[top['supplier_id']]}** ({top['p_disruption_year']:.0%} chance of a disruption next year), "
     f"then {SUPPLIER_NAMES[second['supplier_id']]} ({second['p_disruption_year']:.0%}). The driver that moves "
     f"the weekly disruption chance most is **{sens.iloc[0]['driver'].lower()}** ({sens.iloc[0]['p_low']:.1%} → "
     f"{sens.iloc[0]['p_high']:.1%}), then {sens.iloc[1]['driver'].lower()}.",
     "Bayesian network", "pages/6_Bayesian_Network.py"),
    (":material/inventory_2:", "How much supply is at risk?",
     f"Expected fill rate **{base['fill_rate_mean']:.1%}**, but a stockout in {base['p_any_stockout']:.0%} of "
     f"years. Lost sales average {money(base['revenue_at_risk_mean'])}; 1 year in 20 loses more than "
     f"{money(base['revenue_at_risk_var95'])} (VaR 95%), and those years average "
     f"{money(base['revenue_at_risk_cvar95'])} (CVaR).",
     "Monte Carlo simulation", "pages/7_Monte_Carlo.py"),
    (":material/shield:", "Which mitigation helps most?",
     f"**{best}**: expected lost sales {money(base['revenue_at_risk_mean'])} → "
     f"{money(best_row['revenue_at_risk_mean'])} and P(any stockout) {base['p_any_stockout']:.0%} → "
     f"{best_row['p_any_stockout']:.0%}. "
     + (f"It is the first recommendation in {first_steps.count(lead)} of {len(rows)} threat scenarios."
        if lead == best else ""),
     "scenario simulator", "pages/9_Simulator.py"),
]
with st.grid(3, gap="small"):
    for icon, question, answer, method, page in answers:
        with ui.card(height="stretch"):
            st.markdown(f"#### {icon} {question}")
            st.markdown(answer)
            st.page_link(page, label=f"Details: {method}", icon=":material/arrow_forward:")

# --- Recommendations by threat --------------------------------------------------------------------
with ui.section("Recommendations", "What to do under each threat", icon=":material/recommend:"):
    st.markdown(
        "For each threat in the scenario simulator, the mitigations it recommends in order (each one is the "
        "option that lowers expected lost sales plus inventory carrying cost the most, until nothing more pays "
        "off), and what that sequence buys."
    )
    st.table(
        pd.DataFrame(
            {
                "Threat": [r["threat"].name for r in rows],
                "Recommended mitigations": [" → ".join(r["path"]) or "None needed" for r in rows],
                "P(any stockout)": [f"{r['before']['p_any_stockout']:.0%} → {r['after']['p_any_stockout']:.0%}"
                                    for r in rows],
                "Expected lost sales": [f"{money(r['before']['revenue_at_risk_mean'])} → "
                                        f"{money(r['after']['revenue_at_risk_mean'])}" for r in rows],
                "Patient-weeks lost": [f"{r['before']['patient_weeks_lost_mean']:,.0f} → "
                                       f"{r['after']['patient_weeks_lost_mean']:,.0f}" for r in rows],
            }
        ).set_index("Threat")
    )
    st.caption(
        f"Carrying cost {sim.HOLDING_COST_RATE:.0%} a year of inventory value; a step must save at least "
        f"{money(sim.MIN_GAIN_USD)} and {sim.MIN_GAIN_SHARE:.0%} of the current expected cost. The cost of "
        "qualifying the backup supplier and of the visibility program are not priced yet."
    )
    st.page_link("pages/9_Simulator.py", label="Try a threat, or build your own, in the scenario simulator",
                 icon=":material/play_circle:")

not_first = [r for r in rows if r["path"] and r["path"][0] != lead]
ui.takeaway(
    (f"**{lead}** is the first recommendation in {first_steps.count(lead)} of {len(rows)} threats. "
     if lead else "No threat needs a mitigation. ")
    + (f"The exceptions ({', '.join(r['threat'].name for r in not_first)}) call for "
       f"{', '.join(sorted({r['path'][0].lower() for r in not_first}))} first, because they hit suppliers other than "
       "the intermediate, which is all the backup covers. " if not_first else "")
    + "Recommended action: qualify the EU backup for the intermediate and cost it against the expected savings "
    "above; add finished-goods safety stock where a threat falls outside the intermediate."
)

# --- Confidence and limitations --------------------------------------------------------------------
trust, limits = st.columns(2, gap="small")
with trust, ui.card(height="stretch"):
    st.caption(":material/verified: Validation")
    st.subheader("How far to trust it", anchor=False)
    st.markdown(
        f"""
- **Learned probabilities match the truth:** the Bayesian network's conditional probabilities are within
  {cmp['abs_error'].mean():.3f} of the true values on average ({len(cmp)} entries), because the data was
  generated from a known model.
- **Forecast skill is modest:** on a held-out year the network beats a constant base-rate forecast by
  {scores['skill']:.0%} (Brier skill), on only {scores['events']} disruptions, so this check is noisy.
- **The simulation behaves:** {int(checks['passed'].sum())} of {len(checks)} validation checks pass (full
  service with no disruptions, inventory matching the policy, stable estimates as runs grow).
- **Real drivers:** geopolitical risk, natural hazards and FDA import alerts are real public data for each
  supplier's country or city.
"""
    )
with limits, ui.card(height="stretch"):
    st.caption(":material/construction: Limitations and next steps")
    st.subheader("What it does not cover yet", anchor=False)
    st.markdown(
        """
- **Synthetic outcomes:** disruptions, shipments and demand are simulated from the real drivers, so the
  numbers show the method, not a real network's exposure.
- **Costs not priced:** qualifying the backup, its material premium and the visibility program; the next step
  is a business case with Procurement.
- **Not modelled:** transport-lane and port disruptions, random site outages and allocation between
  distribution centers.
- **Backtest:** the public-data caches run into 2026, so the forecast year can be scored against what
  actually happened to the drivers.
- **Production:** move the pipeline onto shared data (e.g. Databricks), refresh the drivers on a schedule and
  alert when a supplier's forecast crosses a threshold.
"""
    )

ui.up_next(PAGE)
ui.data_sources_footer()
