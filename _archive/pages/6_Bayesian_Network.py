import altair as alt
import pandas as pd
import streamlit as st

import ui
from app_data import SUPPLIER_NAMES, fitted_bn, handoff, load_ground_truth, load_tables
from risk import bayes_net as bn
from risk import network as net

UNKNOWN = "unknown"
CATEGORY_BADGES = {
    "External": ("blue", "External risk"),
    "Internal": ("yellow", "Internal risk"),
    "Mitigation": ("green", "Mitigation"),
    "Outcome": ("red", "Outcome"),
}

tables = load_tables()
sw = tables["supplier_weekly"]
model, noisy_or = fitted_bn()
p_dis, p_q, summary = handoff()
cmp = bn.compare_to_truth(model, sw, load_ground_truth())

ui.page_header(
    "Bayesian network",
    "A Bayesian network links supplier **risk drivers** to the events they cause: a "
    "disruption or a rejected lot, then a late delivery, then a material shortage. "
    "Because the links are explicit, the network can reason in both directions: forward "
    "(*what if this supplier's region becomes unstable?*) and backward (*a shortage "
    "happened, what most likely caused it?*). This addresses a gap Vishnu et al. (2019) "
    "name: most risk models treat risks as independent, when in practice they cascade.",
)

top = summary.sort_values("p_disruption_year", ascending=False).iloc[0]
ui.kpi_row(
    [
        ("Suppliers monitored", f"{len(summary)}", f"{len(sw):,} supplier-weeks of training data."),
        ("Highest-risk supplier", SUPPLIER_NAMES[top["supplier_id"]], "Highest chance of a disruption in the next 52 weeks."),
        ("Its P(≥1 disruption, 52 wk)", f"{top['p_disruption_year']:.0%}"),
        ("Mean error vs. true probabilities", f"{cmp['abs_error'].mean():.3f}",
         "Mean absolute difference between learned and true probabilities across all checked table entries."),
    ]
)

# --- Structure ----------------------------------------------------------------
with ui.section("Structure", "Causes and effects", icon=":material/hub:"):
    with st.container(horizontal=True):
        for color, label in CATEGORY_BADGES.values():
            st.badge(label, color=color)
    graph_slot = st.empty()
    st.caption(
        "The links come from domain knowledge (Wang & Jie, 2019 taxonomy), not from the data. "
        "The probabilities on each link are learned from 1,300 supplier-weeks of history."
    )

# --- What-if ------------------------------------------------------------------
evidence = {}
with ui.section("What-if", "Set the evidence", icon=":material/tune:"):
    st.caption("Set any driver you know; leave the rest as unknown. The network averages over unknown drivers.")
    with st.grid(3, gap="medium"):
        for var in bn.ROOTS:
            choice = st.segmented_control(
                net.BN_LABELS[var],
                [UNKNOWN, *net.BN_STATES[var]],
                default=UNKNOWN,
                required=True,
                key=f"ev_{var}",
            )
            if choice != UNKNOWN:
                evidence[var] = choice
    outcome_row = st.container(horizontal=True)

graph_slot.graphviz_chart(
    bn.to_dot(highlight=evidence),
    width="stretch",
    alt="Bayesian network: geopolitical, hazard and financial drivers cause supply disruptions; "
    "audit and utilization cause quality failures; both lead to late deliveries, then shortages, "
    "with dual sourcing and visibility as mitigations.",
)

with outcome_row:
    for target in bn.OUTCOMES:
        p = bn.p_yes(model, target, evidence)
        p0 = bn.p_yes(model, target)
        st.metric(
            f"P({net.BN_LABELS[target].lower()})",
            f"{p:.1%}",
            delta=round((p - p0) * 100, 1),
            delta_color="inverse",
            delta_description="pp vs. no evidence",
            border=True,
        )

# --- Driver effects -------------------------------------------------------------
with ui.section("Drivers", "How much each driver matters", icon=":material/bolt:"):
    st.markdown(
        "Disruptions and quality failures are modelled as **noisy-OR**: each active driver has its "
        "own weekly chance of triggering the event, and the event happens if any one triggers. "
        "That needs one number per driver instead of one per combination of drivers, so rare "
        "combinations (high geopolitical risk *and* a hurricane *and* financial stress) are "
        "still estimated sensibly from five years of data."
    )
    effects = bn.noisy_or_table(noisy_or)
    cols = st.columns(2, gap="large")
    for col, (event, df) in zip(cols, effects.groupby("event", sort=False)):
        with col:
            st.markdown(f"**{event}**: weekly trigger probability")
            chart = (
                alt.Chart(df)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    y=alt.Y("driver:N", title=None, sort="-x"),
                    x=alt.X("p_trigger_per_week:Q", title="P(triggers the event in a week)", axis=alt.Axis(format="%")),
                    tooltip=["driver:N", alt.Tooltip("p_trigger_per_week:Q", title="Weekly probability", format=".1%")],
                )
            )
            st.altair_chart(chart, alt=f"Weekly chance each driver triggers: {event.lower()}")

# --- Diagnosis ----------------------------------------------------------------
with ui.section("Diagnosis", "What is behind a shortage?", icon=":material/troubleshoot:"):
    outcome = st.segmented_control(
        "Observed outcome",
        ["downstream_stockout", "late_short_delivery"],
        format_func=lambda v: net.BN_LABELS[v],
        default="downstream_stockout",
        required=True,
        key="diag_outcome",
    )
    diag = bn.diagnose(model, outcome)
    st.markdown(
        f"How much more likely each driver becomes once we know a **{net.BN_LABELS[outcome].lower()}** "
        "happened. A lift of 2× means the driver is twice as common in weeks with that outcome."
    )
    chart = (
        alt.Chart(diag)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            y=alt.Y("driver:N", title=None, sort="-x"),
            x=alt.X("lift:Q", title="Lift: P(driver | outcome) ÷ P(driver)"),
            tooltip=[
                "driver:N",
                "category:N",
                alt.Tooltip("prior:Q", title="Usual probability", format=".1%"),
                alt.Tooltip("posterior:Q", title="Given the outcome", format=".1%"),
                alt.Tooltip("lift:Q", title="Lift", format=".2f"),
            ],
        )
    )
    rule = alt.Chart(pd.DataFrame({"x": [1]})).mark_rule(strokeDash=[4, 4]).encode(x="x:Q")
    st.altair_chart(chart + rule, alt="Supply disruptions and quality failures are the strongest signals behind a shortage")
    st.caption("Mitigations sit left of the dashed line at 1×: they are less common in shortage weeks, because they prevent them.")

# --- Hand-off -----------------------------------------------------------------
with ui.section("Hand-off", "Probabilities for the Monte Carlo", icon=":material/forward:"):
    st.markdown(
        "For each supplier, the network turns today's risk picture into a **weekly disruption "
        "probability for the next 52 weeks**. Geopolitical risk, financial stress, audits and "
        "utilization follow Markov chains fitted to history, so an unusual state drifts back "
        "toward normal. Natural hazards follow each region's seasons. The Monte Carlo page uses "
        "these probabilities directly."
    )
    show = summary.assign(supplier=summary["supplier_id"].map(SUPPLIER_NAMES))
    st.dataframe(
        show,
        hide_index=True,
        column_order=[
            "supplier",
            "geopolitical_risk",
            "financial_stress",
            "quality_audit",
            "dual_sourced",
            "visibility",
            "p_disruption_wk_avg",
            "p_disruption_year",
            "p_quality_failure_avg",
        ],
        column_config={
            "supplier": "Supplier",
            "geopolitical_risk": "Geopolitical risk now",
            "financial_stress": "Financial stress now",
            "quality_audit": "Last audit",
            "dual_sourced": "Dual sourced",
            "visibility": "Visibility",
            "p_disruption_wk_avg": st.column_config.NumberColumn("Avg weekly P(disruption)", format="percent"),
            "p_disruption_year": st.column_config.ProgressColumn(
                "P(≥1 disruption in 52 wk)", format="percent", min_value=0, max_value=1
            ),
            "p_quality_failure_avg": st.column_config.NumberColumn("Avg P(lot rejected)", format="percent"),
        },
        alt="Disruption and quality-failure probabilities per supplier for the next 52 weeks",
    )
    weekly = (
        p_dis.rename(index=SUPPLIER_NAMES)
        .T.assign(week_start=pd.date_range(net.HORIZON_START, periods=p_dis.shape[1], freq="7D"))
        .melt(id_vars="week_start", var_name="supplier", value_name="p")
    )
    chart = (
        alt.Chart(weekly)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("week_start:T", title="Week"),
            y=alt.Y("p:Q", title="P(disruption starts that week)", axis=alt.Axis(format="%")),
            color=alt.Color("supplier:N", title="Supplier"),
            tooltip=["supplier:N", alt.Tooltip("week_start:T", title="Week"), alt.Tooltip("p:Q", format=".1%")],
        )
    )
    st.altair_chart(
        chart,
        alt="SUP_INT in China has by far the highest weekly disruption probability; others peak in their hazard seasons",
    )
    st.page_link("pages/7_Supplier_Profile.py", label="See one supplier's full risk profile", icon=":material/badge:")

# --- Validation ---------------------------------------------------------------
with ui.section("Validation", "Checked against the ground truth", icon=":material/verified:"):
    well = cmp[cmp["n_rows"] >= 100]
    with st.container(horizontal=True):
        st.metric("CPT entries checked", len(cmp), border=True)
        st.metric("Mean absolute error", f"{cmp['abs_error'].mean():.3f}", border=True)
        st.metric("Max error, cells with ≥100 rows", f"{well['abs_error'].max():.3f}", border=True)
    st.markdown(
        "Because the data was generated from known probabilities, we can check how well the "
        "network recovers them. Points on the dashed line are recovered exactly. Larger points "
        "are backed by more data; the few far from the line are combinations seen fewer than "
        "50 times in five years."
    )
    base = alt.Chart(cmp.assign(variable=cmp["variable"].map(net.BN_LABELS)))
    points = base.mark_circle(opacity=0.8).encode(
        x=alt.X("true_p_yes:Q", title="True probability", axis=alt.Axis(format="%")),
        y=alt.Y("p_yes:Q", title="Learned probability", axis=alt.Axis(format="%")),
        size=alt.Size("n_rows:Q", title="Training rows", scale=alt.Scale(range=[40, 400])),
        color=alt.Color("variable:N", title="Variable"),
        tooltip=[
            "variable:N",
            "condition:N",
            alt.Tooltip("n_rows:Q", title="Training rows"),
            alt.Tooltip("true_p_yes:Q", title="True", format=".1%"),
            alt.Tooltip("p_yes:Q", title="Learned", format=".1%"),
        ],
    )
    diagonal = alt.Chart(pd.DataFrame({"v": [0, 1]})).mark_line(strokeDash=[4, 4], color="gray").encode(x="v:Q", y="v:Q")
    st.altair_chart(diagonal + points, alt="Learned probabilities sit close to the true ones, especially where data is plentiful")

ui.data_sources_footer()
