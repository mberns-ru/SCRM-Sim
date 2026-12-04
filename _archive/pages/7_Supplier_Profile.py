import altair as alt
import pandas as pd
import streamlit as st

import ui
from app_data import SUPPLIER_NAMES, handoff, load_tables, run_monte_carlo
from risk import bayes_net as bn
from risk import monte_carlo as mc
from risk import network as net
from risk import profile

tables = load_tables()
sw = tables["supplier_weekly"]

ui.page_header(
    "Supplier risk profile",
    "Everything about one supplier in one place: who they are, how often they have been disrupted, "
    "their quality record, the Bayesian network's forecast for the coming year, and what their "
    "disruptions do to supply in the Monte Carlo simulation.",
)

sup = st.pills(
    "Supplier",
    net.SUPPLIERS,
    default="SUP_INT",
    required=True,
    format_func=lambda s: SUPPLIER_NAMES[s],
    key="supplier",
    bind="query-params",
)

p_dis, _, summary = handoff()
row = summary.set_index("supplier_id").loc[sup]
stats = profile.episode_stats(tables["disruption_events"], sup)
rejections = profile.rejections_by_quarter(tables["shipments"], sup)

ui.kpi_row(
    [
        ("Disruption episodes, 2021–25", f"{stats['count']}",
         f"Median length {stats['median_wk']:.0f} weeks." if stats["count"] else None),
        ("P(≥1 disruption, next 52 wk)", f"{row['p_disruption_year']:.0%}",
         "From the Bayesian network's forecast of this supplier's risk drivers."),
        ("On time in full", f"{profile.otif(tables['shipments'], sup):.1%}", "Share of shipments, 2021–25."),
        ("Lots rejected, 2021–25", f"{int(rejections['rejected_lots'].sum())}"),
    ]
)

# --- Profile ------------------------------------------------------------------
with ui.section("Profile", "Supplier facts", icon=":material/badge:"):
    facts_col, drivers_col = st.columns([3, 2], gap="large")
    with facts_col:
        facts = profile.supplier_facts(tables["nodes"], tables["lanes"], sw, sup)
        st.table(pd.Series(facts, name="").to_frame(), alt=f"Key facts about {sup}")
    with drivers_col:
        st.markdown("**Risk drivers this week**")
        state = bn.current_state(sw).loc[sup]
        risky = {"geopolitical_risk": ("high", "medium"), "financial_stress": ("yes",),
                 "quality_audit": ("fail", "marginal"), "capacity_util": ("high",)}
        for var, bad in risky.items():
            value = state[var]
            color = "red" if value == bad[0] else "orange" if value in bad else "green"
            st.badge(f"{net.BN_LABELS[var]}: {value}", color=color)
        st.caption("Red and orange mark drivers that raise this supplier's disruption or quality risk.")

# --- Supply risk ----------------------------------------------------------------
with ui.section("Supply risk", "Disruption history", icon=":material/warning:"):
    ev = profile.episodes(tables["disruption_events"], sup)
    history = alt.Scale(domain=[pd.Timestamp(net.START_DATE), pd.Timestamp(net.HORIZON_START)])
    if ev.empty:
        st.caption("No disruptions recorded for this supplier in 2021–25.")
    else:
        gantt = (
            alt.Chart(ev)
            .mark_bar(cornerRadius=3, height=14)
            .encode(
                x=alt.X("start:T", title=None, scale=history),
                x2="end:T",
                y=alt.Y("event_id:N", title=None, sort=alt.EncodingSortField("start"), axis=None),
                color=alt.Color("cause:N", title="Cause", scale=alt.Scale(domain=ui.CAUSES, range=ui.CAUSE_COLORS)),
                tooltip=[
                    alt.Tooltip("start:T", title="Started"),
                    alt.Tooltip("duration_wk:Q", title="Weeks"),
                    "cause:N",
                    alt.Tooltip("cause_category:N", title="Risk category"),
                    alt.Tooltip("visibility:N", title="In visibility program"),
                ],
            )
            .properties(height=max(80, 22 * len(ev)))
        )
        st.altair_chart(gantt, alt=f"{sup} had {len(ev)} disruption episodes between 2021 and 2025")
        st.caption("Each bar is one disruption episode, from when the supplier stopped shipping to when it recovered.")

    own = sw[sw["supplier_id"] == sup].assign(week_start=lambda d: pd.to_datetime(d["week_start"]))
    own = own.assign(week_end=own["week_start"] + pd.Timedelta(days=7))
    strip = (
        alt.Chart(own)
        .mark_rect()
        .encode(
            x=alt.X("week_start:T", title=None, scale=history),
            x2=alt.X2("week_end:T"),
            color=alt.Color(
                "geopolitical_risk:N",
                title=f"Geopolitical risk, {row['region']}",
                scale=alt.Scale(domain=net.BN_STATES["geopolitical_risk"], range=["#dbeafe", "#7fb0ec", "#1d5fae"]),
            ),
            tooltip=[alt.Tooltip("week_start:T", title="Week"), alt.Tooltip("geopolitical_risk:N", title="Geopolitical risk")],
        )
        .properties(height=36)
    )
    st.altair_chart(strip, alt=f"Geopolitical risk regime in {row['region']} over 2021 to 2025")
    st.caption(f"Geopolitical risk in {row['region']} over the same period. Disruptions cluster when it is high.")

# --- Quality ------------------------------------------------------------------
with ui.section("Quality", "Audits and rejected lots", icon=":material/fact_check:"):
    audit_col, reject_col = st.columns(2, gap="large")
    with audit_col:
        st.markdown("**Quarterly audit result**")
        audits = profile.audit_history(sw, sup)
        chart = (
            alt.Chart(audits)
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                x=alt.X("quarter_start:T", title=None),
                y=alt.Y("audit:N", title=None, sort=ui.AUDIT_STATES),
                color=alt.Color("audit:N", title="Result", scale=alt.Scale(domain=ui.AUDIT_STATES, range=ui.AUDIT_COLORS)),
                tooltip=[alt.Tooltip("quarter_start:T", title="Quarter starting"), alt.Tooltip("audit:N", title="Result")],
            )
            .properties(height=150)
        )
        st.altair_chart(chart, alt=f"Quarterly audit results for {sup}")
    with reject_col:
        st.markdown("**Rejected lots per quarter**")
        chart = (
            alt.Chart(rejections)
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                x=alt.X("quarter_start:T", title=None),
                y=alt.Y("rejected_lots:Q", title="Lots", axis=alt.Axis(tickMinStep=1)),
                tooltip=[alt.Tooltip("quarter_start:T", title="Quarter starting"), alt.Tooltip("rejected_lots:Q", title="Rejected lots")],
            )
            .properties(height=150)
        )
        st.altair_chart(chart, alt=f"Rejected lots per quarter for {sup}")
    st.caption("A marginal or failed audit, or running near capacity, raises the chance of a rejected lot.")

# --- Forecast -----------------------------------------------------------------
with ui.section("Forecast", "Next 52 weeks", icon=":material/trending_up:"):
    weekly = (
        p_dis.T.assign(week=pd.date_range(net.HORIZON_START, periods=p_dis.shape[1], freq="7D"))
        .melt(id_vars="week", var_name="supplier", value_name="p")
    )
    weekly["selected"] = weekly["supplier"] == sup
    base = alt.Chart(weekly).encode(
        x=alt.X("week:T", title="Week"),
        y=alt.Y("p:Q", title="P(disruption starts that week)", axis=alt.Axis(format="%")),
        detail="supplier:N",
        tooltip=["supplier:N", alt.Tooltip("week:T", title="Week"), alt.Tooltip("p:Q", format=".1%")],
    )
    others = base.transform_filter(~alt.datum.selected).mark_line(strokeWidth=1.2, color="#c8c8c8")
    mine = base.transform_filter(alt.datum.selected).mark_line(strokeWidth=2.5)
    st.altair_chart(others + mine, alt=f"Weekly disruption probability for {sup}, with other suppliers in gray")
    st.caption(
        f"{SUPPLIER_NAMES[sup]} in color, other suppliers in gray. Average weekly probability "
        f"{row['p_disruption_wk_avg']:.1%}; chance of a rejected lot {row['p_quality_failure_avg']:.1%} per shipment."
    )
    st.page_link("pages/6_Bayesian_Network.py", label="How the forecast is made", icon=":material/hub:")

# --- Impact -------------------------------------------------------------------
with ui.section("Impact", "Effect on supply", icon=":material/local_shipping:"):
    results, base_summary, _ = run_monte_carlo()
    drivers = mc.stockout_drivers(results["Baseline"]).set_index("supplier_id").loc[sup]
    if not drivers["active"]:
        st.info(
            "This is the qualified backup supplier. It does not supply Product X in the baseline, so its "
            "disruptions do not affect supply today. The dual-sourcing scenario on the Monte Carlo page "
            "brings it into use.",
            icon=":material/info:",
        )
    else:
        st.markdown(
            f"In the baseline simulation, {sup} was down **{drivers['disrupted_wk_stockout_runs']:.1f} weeks** on "
            f"average in years that ended with a stockout, against **{drivers['disrupted_wk_other_runs']:.1f} weeks** "
            "in years that did not. The bigger the gap, the more this supplier's disruptions drive shortages."
        )
    stress = st.toggle("Stress test: hold geopolitical risk at high all year", key="profile_stress")
    if stress:
        _, stressed, _ = run_monte_carlo((sup,))
        b = base_summary.set_index("scenario").loc["Baseline"]
        s = stressed.set_index("scenario").loc["Baseline"]
        ui.kpi_row(
            [
                ("P(at least one stockout)", f"{s['p_any_stockout']:.0%}",
                 f"Baseline without the stress test: {b['p_any_stockout']:.0%}."),
                ("Expected fill rate", f"{s['fill_rate_mean']:.1%}", f"Baseline: {b['fill_rate_mean']:.1%}."),
                ("Revenue at risk (95% VaR)", f"${s['revenue_at_risk_var95'] / 1e6:,.1f}M",
                 f"Baseline: ${b['revenue_at_risk_var95'] / 1e6:,.1f}M."),
            ]
        )
        st.caption(
            f"Change from baseline: P(stockout) {100 * (s['p_any_stockout'] - b['p_any_stockout']):+.0f} points, "
            f"fill rate {100 * (s['fill_rate_mean'] - b['fill_rate_mean']):+.1f} points."
        )
    st.page_link("pages/5_Monte_Carlo.py", label="Compare mitigation scenarios", icon=":material/casino:")

ui.data_sources_footer()
