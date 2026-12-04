import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import ui
from app_data import SUPPLIER_NAMES, run_monte_carlo
from risk import monte_carlo as mc
from risk import network as net

SCENARIO_NAMES = [s.name for s in mc.SCENARIOS]


def money(x: float) -> str:
    return f"${x / 1e6:,.1f}M"


ui.page_header(
    "Monte Carlo simulation",
    f"The simulation plays the {net.PRODUCT} network forward **one week at a time for the next "
    "52 weeks**, thousands of times. Each run draws its own supplier disruptions, lead times, "
    "rejected lots and patient demand, so together the runs show the *range* of outcomes, "
    "not just the average. Disruption and reject probabilities come from the Bayesian network. "
    "Lead times, disruption lengths and demand are fitted from five years of history."
)
st.page_link("pages/6_Bayesian_Network.py", label="See where the disruption probabilities come from", icon=":material/hub:")

# --- Controls -----------------------------------------------------------------
with ui.section("Inputs", "Stress test", icon=":material/tune:"):
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    with left:
        shocked = st.pills(
            "Hold geopolitical risk at *high* all year for",
            net.SUPPLIERS,
            selection_mode="multi",
            format_func=lambda s: SUPPLIER_NAMES[s],
            key="shocked",
            help="Sets the Bayesian network's geopolitical driver to high for these suppliers, "
            "recomputes their disruption probabilities and reruns every scenario.",
        )
    with right:
        n_runs = st.segmented_control(
            "Runs per scenario",
            [1000, 5000],
            default=5000,
            required=True,
            format_func=lambda n: f"{n:,}",
            key="n_runs",
        )

with st.spinner("Simulating 52 weeks for every scenario..."):
    results, summary, inputs = run_monte_carlo(tuple(sorted(shocked)), n_runs)
summary = summary.set_index("scenario")
base = summary.loc["Baseline"]

# --- Headline -----------------------------------------------------------------
st.subheader(":material/monitoring: Baseline risk for the next 52 weeks", anchor=False)
ui.kpi_row(
    [
        ("Expected fill rate", f"{base['fill_rate_mean']:.1%}",
         "Share of patient demand served from stock, averaged over runs."),
        ("P(at least one stockout)", f"{base['p_any_stockout']:.0%}",
         "Share of runs with at least one week of unmet demand."),
        ("Expected patient-weeks lost", f"{base['patient_weeks_lost_mean']:,.0f}",
         f"Unserved packs × {net.PATIENT_WEEKS_PER_PACK} weeks of therapy per pack."),
        ("Revenue at risk (95% VaR)", money(base["revenue_at_risk_var95"]),
         "In 1 run out of 20, lost sales exceed this amount."),
    ]
)

# --- Scenarios ----------------------------------------------------------------
with ui.section("Mitigation", "Scenarios", icon=":material/compare_arrows:"):
    st.caption(
        "All scenarios use the same random draws (common random numbers), so differences come "
        "from the mitigation, not from luck. Mitigations follow Wang & Jie (2019): flexibility, "
        "redundancy and visibility."
    )
    for sc in mc.SCENARIOS:
        st.markdown(f"- **{sc.name}:** {sc.description}")

    table = summary.reset_index()
    table["revenue_at_risk_var95_m"] = table["revenue_at_risk_var95"] / 1e6
    table["revenue_at_risk_mean_m"] = table["revenue_at_risk_mean"] / 1e6
    table["inventory_value_m"] = table["inventory_value_mean"] / 1e6
    st.dataframe(
        table,
        hide_index=True,
        column_order=[
            "scenario",
            "fill_rate_mean",
            "fill_rate_p5",
            "p_any_stockout",
            "stockout_weeks_mean",
            "patient_weeks_lost_mean",
            "revenue_at_risk_mean_m",
            "revenue_at_risk_var95_m",
            "inventory_value_m",
        ],
        column_config={
            "scenario": st.column_config.TextColumn("Scenario", pinned=True),
            "fill_rate_mean": st.column_config.NumberColumn("Fill rate", format="percent"),
            "fill_rate_p5": st.column_config.NumberColumn(
                "Fill rate, bad year (P5)", format="percent", help="5% of runs do worse than this."
            ),
            "p_any_stockout": st.column_config.ProgressColumn("P(any stockout)", format="percent", min_value=0, max_value=1),
            "stockout_weeks_mean": st.column_config.NumberColumn("Stockout weeks", format="%.1f"),
            "patient_weeks_lost_mean": st.column_config.NumberColumn("Patient-weeks lost", format="localized"),
            "revenue_at_risk_mean_m": st.column_config.NumberColumn("Expected lost sales ($M)", format="%.1f"),
            "revenue_at_risk_var95_m": st.column_config.NumberColumn("95% VaR ($M)", format="%.1f"),
            "inventory_value_m": st.column_config.NumberColumn(
                "Avg inventory held ($M)", format="%.1f", help="Working capital tied up in the network."
            ),
        },
        alt="Risk metrics for each mitigation scenario",
    )

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**How likely is a large loss?**")
        curves = []
        probs = np.linspace(0, 0.5, 101)
        for name, r in results.items():
            q = np.quantile(r["revenue_lost"], 1 - probs)
            curves.append(pd.DataFrame({"scenario": name, "p_exceed": probs, "loss_m": q / 1e6}))
        curves = pd.concat(curves)
        chart = (
            alt.Chart(curves)
            .mark_line(strokeWidth=2, interpolate="step-after")
            .encode(
                x=alt.X("loss_m:Q", title="Lost sales over 52 weeks ($M)"),
                y=alt.Y("p_exceed:Q", title="Chance of losing more", axis=alt.Axis(format="%")),
                color=alt.Color("scenario:N", title="Scenario", sort=SCENARIO_NAMES),
                tooltip=[
                    "scenario:N",
                    alt.Tooltip("loss_m:Q", title="Lost sales ($M)", format=".1f"),
                    alt.Tooltip("p_exceed:Q", title="Chance of exceeding", format=".0%"),
                ],
            )
        )
        st.altair_chart(chart, alt="Loss exceedance curves: dual sourcing pushes the chance of a large loss closest to zero")
        st.caption("Read across: how likely each scenario is to lose more than a given amount.")
    with right:
        st.markdown("**Risk reduced vs. inventory held**")
        trade = table[["scenario", "inventory_value_m", "revenue_at_risk_mean_m"]]
        pts = alt.Chart(trade).encode(
            x=alt.X("inventory_value_m:Q", title="Avg inventory held ($M)", scale=alt.Scale(zero=False)),
            y=alt.Y("revenue_at_risk_mean_m:Q", title="Expected lost sales ($M)"),
            tooltip=[
                "scenario:N",
                alt.Tooltip("inventory_value_m:Q", title="Inventory ($M)", format=".1f"),
                alt.Tooltip("revenue_at_risk_mean_m:Q", title="Expected lost sales ($M)", format=".2f"),
            ],
        )
        chart = pts.mark_circle(size=120) + pts.mark_text(align="left", dx=8, dy=-6).encode(text="scenario:N")
        st.altair_chart(chart, alt="Dual sourcing cuts expected lost sales the most for a modest rise in inventory")
        st.caption("Lower is less risk; further right ties up more working capital. Lower-left is best.")

# --- Scenario detail ----------------------------------------------------------
with ui.section("Detail", "Inside one scenario", icon=":material/zoom_in:"):
    chosen = st.segmented_control("Scenario", SCENARIO_NAMES, default="Baseline", required=True, key="detail")
    r = results[chosen]

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("**Finished-goods cover at the distribution centers**")
        cover = r["weeks_of_cover"]
        weeks = pd.date_range(net.HORIZON_START, periods=cover.shape[1], freq="7D")
        q = np.quantile(cover, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
        fan = pd.DataFrame({"week": weeks, "p5": q[0], "p25": q[1], "p50": q[2], "p75": q[3], "p95": q[4]})
        fb = alt.Chart(fan).encode(x=alt.X("week:T", title="Week"))
        chart = (
            fb.mark_area(opacity=0.2).encode(y=alt.Y("p5:Q", title="Weeks of demand on hand"), y2="p95:Q")
            + fb.mark_area(opacity=0.35).encode(y="p25:Q", y2="p75:Q")
            + fb.mark_line(strokeWidth=2).encode(
                y="p50:Q",
                tooltip=[
                    alt.Tooltip("week:T", title="Week"),
                    alt.Tooltip("p50:Q", title="Median", format=".1f"),
                    alt.Tooltip("p25:Q", title="P25", format=".1f"),
                    alt.Tooltip("p5:Q", title="P5", format=".1f"),
                ],
            )
        )
        st.altair_chart(chart, alt=f"{chosen}: median weeks of cover with 50% and 90% bands; the lower band touches zero when stock runs out")
        st.caption("Line: median run. Dark band: middle 50% of runs. Light band: middle 90%. Zero means a stockout.")
    with right:
        st.markdown("**Which supplier drives the stockouts?**")
        drivers = mc.stockout_drivers(r)
        drivers = drivers[drivers["active"]].assign(supplier=lambda d: d["supplier_id"].map(SUPPLIER_NAMES))
        st.dataframe(
            drivers,
            hide_index=True,
            column_order=["supplier", "disrupted_wk_stockout_runs", "disrupted_wk_other_runs", "gap_wk"],
            column_config={
                "supplier": "Supplier",
                "disrupted_wk_stockout_runs": st.column_config.NumberColumn("Weeks down, stockout runs", format="%.1f"),
                "disrupted_wk_other_runs": st.column_config.NumberColumn("Weeks down, other runs", format="%.1f"),
                "gap_wk": st.column_config.NumberColumn("Gap", format="%.1f"),
            },
            alt="Average weeks each supplier was disrupted, in runs with and without a stockout",
        )
        st.caption(
            "A large gap means the supplier was down much longer in the runs that ended in a "
            "stockout, so its disruptions are what cause them."
        )

# --- Method -------------------------------------------------------------------
with st.expander("Method and assumptions", icon=":material/description:"):
    d = inputs.demand
    st.markdown(
        f"""
- **Network:** four buffers of purchased material, then API, drug product and finished goods. Each site
  produces up to an order-up-to level (lead time + review period + safety stock), limited by
  capacity and by the inputs on hand. Inputs are consumed 1:1 in pack equivalents.
- **Disruptions:** each week a supplier that is not already down starts a disruption with the
  Bayesian network's probability for that supplier and week. Durations are lognormal by cause
  (fitted from {len(inputs.durations['cause_p'])} causes in the event history). Suppliers in the
  visibility program recover in {inputs.durations['vis_mult']:.0%} of the time.
- **Quality:** each shipment is rejected in full with the network's lot-rejection probability.
- **Lead times:** lognormal per supplier, fitted from on-time-in-full shipments.
- **Demand:** log-linear trend + yearly cycle fitted to history; weekly noise σ = {d['sigma']:.3f} (log scale); demand
  spikes of {d['spike_mult']:.2f}× in {d['spike_p']:.1%} of weeks.
- **Shortages** are lost, not backordered. A pack is {net.PATIENT_WEEKS_PER_PACK} weeks of therapy and sells for
  ${net.PACK_PRICE_USD:,}.
- **Not modelled:** manufacturing-site outages, transport disruptions between sites, allocation between
  distribution centers, and the cost of qualifying the backup supplier.
"""
    )

ui.data_sources_footer()
