import altair as alt
import pandas as pd
import streamlit as st

import ui
from app_data import SUPPLIER_NAMES, fitted_bn, handoff, holdout, load_ground_truth, load_tables
from risk import bayes_net as bn
from risk import network as net

UNKNOWN = "unknown"
CATEGORY_BADGES = {
    "External": ("blue", "External risk"),
    "Internal": ("orange", "Internal risk"),
    "Mitigation": ("green", "Mitigation"),
    "Outcome": ("red", "Outcome"),
}
BLUE, TERRACOTTA = ui.CAUSE_COLORS[0], ui.CAUSE_COLORS[1]

tables = load_tables()
sw = tables["supplier_weekly"]
truth = load_ground_truth()
model, noisy_or = fitted_bn()
p_dis, p_q, summary = handoff()
cmp = bn.compare_to_truth(model, sw, truth)
pred = holdout()
scores = bn.brier_scores(pred)

ui.page_header(
    "Bayesian network",
    "A Bayesian network is a map of cause and effect with a probability on every link. Here it links "
    "each supplier's **risk drivers** to the events they cause (a disruption or a rejected lot), then to a "
    "late delivery, then to a material shortage. The links come from domain knowledge; the probabilities "
    f"are learned from {len(sw):,} supplier-weeks of history. Because the links are explicit, the network "
    "reasons in both directions, as in Lawrence et al. (2020): forward (*what if this supplier's country "
    "becomes unstable?*) and backward (*a shortage happened; what most likely caused it?*).",
)

top = summary.sort_values("p_disruption_year", ascending=False).iloc[0]
ui.kpi_row(
    [
        ("Training data", f"{len(sw):,}", "Supplier-weeks, 2021–2025: 5 suppliers × 260 weeks.", ":material/dataset:"),
        ("Highest-risk supplier", top["supplier_id"],
         f"{SUPPLIER_NAMES[top['supplier_id']]}: highest chance of a disruption in the next 52 weeks.",
         ":material/warning:"),
        ("Its P(≥1 disruption, 52 wk)", f"{top['p_disruption_year']:.0%}",
         "Chance that at least one disruption starts in the forecast year.", ":material/event_busy:"),
        ("Mean error vs. true probabilities", f"{cmp['abs_error'].mean():.3f}",
         "Mean absolute difference between learned and true probabilities across every table entry.",
         ":material/verified:"),
    ]
)

# --- Structure and what-if ------------------------------------------------------------
evidence = {}
with ui.section("Forward reasoning", "What if a driver changes?", icon=":material/tune:"):
    with st.container(horizontal=True):
        for color, label in CATEGORY_BADGES.values():
            st.badge(label, color=color)
    graph_slot = st.empty()
    st.caption(
        "Six risk drivers (three from real public data: geopolitical risk, natural hazards and FDA regulatory "
        "actions) feed two events. Dual sourcing and supply visibility are mitigations that weaken the later links. "
        "Each event shows its probability, and each link shows how much the evidence set below "
        "moves the probability of the node it points to along that link, in percentage points: "
        "**:red[red]** raises risk, **:green[green]** lowers it, black leaves it unchanged."
    )
    def reset_evidence():
        for var in bn.ROOTS:
            st.session_state[f"ev_{var}"] = UNKNOWN

    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown("**Set the evidence.** Set any driver you know; the network averages over the ones left unknown.")
        st.space("stretch")
        st.button("Reset", icon=":material/restart_alt:", on_click=reset_evidence, key="ev_reset",
                  disabled=all(st.session_state.get(f"ev_{v}", UNKNOWN) == UNKNOWN for v in bn.ROOTS))
    with st.grid(4, gap="medium"):
        for var in bn.ROOTS:
            choice = st.segmented_control(
                net.BN_LABELS[var], [UNKNOWN, *net.BN_STATES[var]], default=UNKNOWN, required=True, key=f"ev_{var}"
            )
            if choice != UNKNOWN:
                evidence[var] = choice
    with st.grid(len(bn.OUTCOMES), gap="small"):
        for target in bn.OUTCOMES:
            p, p0 = bn.p_yes(model, target, evidence), bn.p_yes(model, target)
            with ui.surface("muted", height="stretch"):
                st.metric(
                    f"P({net.BN_LABELS[target].lower()})", f"{p:.1%}", delta=round((p - p0) * 100, 1),
                    delta_color="inverse", delta_description="pp vs. no evidence",
                )
    ui.equations([
        (r"P(X_1,\dots,X_n) = \prod_{i=1}^{n} P\big(X_i \mid \mathrm{Pa}(X_i)\big)",
         "The joint distribution factorizes over the graph: each node needs only a table conditioned on its "
         "parents $\\mathrm{Pa}(X_i)$."),
        (r"P(Y \mid \mathbf{e}) = \frac{\sum_{\mathbf{h}} P(Y, \mathbf{h}, \mathbf{e})}"
         r"{\sum_{y}\sum_{\mathbf{h}} P(y, \mathbf{h}, \mathbf{e})}",
         "Forward query: sum out the unknown nodes $\\mathbf{h}$ given the evidence $\\mathbf{e}$ (exact, by "
         "variable elimination)."),
    ])

graph_slot.graphviz_chart(
    bn.to_dot(highlight=evidence, effects=bn.evidence_effects(model, evidence)),
    width="stretch",
    alt="Bayesian network: geopolitical, hazard, financial and regulatory drivers cause supply disruptions; "
    "audit, utilization and regulatory drivers cause quality failures; both lead to late deliveries, then "
    "shortages, with dual sourcing and visibility as mitigations.",
)

# --- Drivers -------------------------------------------------------------------------------
sens = bn.sensitivity(model, "supply_disruption")
with ui.section("Drivers", "How much each driver matters", icon=":material/bolt:"):
    st.markdown(
        "Disruptions and quality failures are **noisy-OR** nodes: each active driver has its own weekly chance "
        "of triggering the event, plus a small background (leak) chance, and the event happens if any one "
        "triggers. That needs one number per driver state rather than one per combination, so rare "
        "combinations are still estimated sensibly from five years of data."
    )
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Weekly trigger probability: learned and true**")
        effects = bn.noisy_or_table(noisy_or, truth)
        effects = effects[effects["event"] == net.BN_LABELS["supply_disruption"]]
        bars = alt.Chart(effects).mark_bar(cornerRadiusEnd=4, color=BLUE).encode(
            y=alt.Y("driver:N", title=None, sort="-x"),
            x=alt.X("p_trigger_per_week:Q", title="P(starts a disruption in a week)", axis=alt.Axis(format="%")),
            tooltip=[
                "driver:N",
                alt.Tooltip("p_trigger_per_week:Q", title="Learned", format=".1%"),
                alt.Tooltip("true_p_trigger:Q", title="True", format=".1%"),
            ],
        )
        ticks = alt.Chart(effects).mark_tick(color="#1D2622", thickness=2, size=18).encode(
            y=alt.Y("driver:N", sort="-x"), x="true_p_trigger:Q"
        )
        st.altair_chart((bars + ticks).configure(background="transparent"),
                        alt="Learned noisy-OR trigger probabilities for supply disruption, with the true values as ticks")
        st.caption("Bars: learned from the data. Black ticks: the true value used to generate it.")
    with right:
        st.markdown("**Sensitivity: P(disruption) as each driver swings from best to worst**")
        tornado = alt.Chart(sens).encode(y=alt.Y("driver:N", title=None, sort=alt.SortField("swing", order="descending")))
        chart = (
            tornado.mark_bar(cornerRadius=4, color=TERRACOTTA, height=18).encode(
                x=alt.X("p_low:Q", title="P(disruption starts in a week)", axis=alt.Axis(format="%")),
                x2="p_high:Q",
                tooltip=[
                    "driver:N",
                    alt.Tooltip("low_state:N", title="Best state"),
                    alt.Tooltip("p_low:Q", title="P at best", format=".1%"),
                    alt.Tooltip("high_state:N", title="Worst state"),
                    alt.Tooltip("p_high:Q", title="P at worst", format=".1%"),
                ],
            )
            + alt.Chart(pd.DataFrame({"x": [sens["p_base"].iloc[0]]})).mark_rule(strokeDash=[4, 4]).encode(x="x:Q")
        )
        st.altair_chart(chart.configure(background="transparent"),
                        alt="Tornado chart: natural hazards and geopolitical risk move the disruption probability most")
        st.caption("Each bar spans the driver's best to worst state, with the others averaged over. "
                   "Dashed line: the average week.")
    ui.equations([
        (r"P(D = \text{yes} \mid \mathbf{x}) = 1 - (1 - q_0) \prod_{i \,:\, x_i \neq \text{base}} \left(1 - q_{i, x_i}\right)",
         "Noisy-OR: $q_0$ is the leak (background) probability and $q_{i,s}$ the chance that driver $i$ in state "
         "$s$ triggers the event on its own; a driver at its baseline state adds nothing."),
        (r"\hat{\mathbf{q}} = \arg\max_{\mathbf{q}} \sum_{w} \Big[ y_w \log p_w(\mathbf{q}) "
         r"+ (1 - y_w) \log\big(1 - p_w(\mathbf{q})\big) \Big]",
         "Maximum likelihood over the supplier-weeks $w$ ($y_w = 1$ if a disruption started), fitted on the logit "
         "scale with L-BFGS-B. Nodes that are not noisy-OR use full tables with a BDeu prior."),
        (r"\Delta_d = \max_{s} P(D = \text{yes} \mid X_d = s) - \min_{s} P(D = \text{yes} \mid X_d = s)",
         "Tornado swing of driver $d$, with every other driver averaged over its marginal distribution."),
    ])
ui.takeaway(
    f"**{sens.iloc[0]['driver']}** moves the weekly chance of a disruption the most, from "
    f"{sens.iloc[0]['p_low']:.1%} to {sens.iloc[0]['p_high']:.1%}, followed by "
    f"{sens.iloc[1]['driver'].lower()} ({sens.iloc[1]['p_low']:.1%} to {sens.iloc[1]['p_high']:.1%}). "
    f"Regulatory risk has the smallest effect on disruptions ({sens.set_index('variable').loc['regulatory_risk', 'p_low']:.1%} "
    f"to {sens.set_index('variable').loc['regulatory_risk', 'p_high']:.1%}); it acts mainly through rejected lots."
)

# --- Diagnosis -----------------------------------------------------------------------------
with ui.section("Backward reasoning", "What is behind a shortage?", icon=":material/troubleshoot:"):
    outcome = st.segmented_control(
        "Observed outcome", ["downstream_stockout", "late_short_delivery"],
        format_func=lambda v: net.BN_LABELS[v], default="downstream_stockout", required=True, key="diag_outcome",
    )
    diag = bn.diagnose(model, outcome)
    st.markdown(
        f"How much more likely each driver or event becomes once we know a **{net.BN_LABELS[outcome].lower()}** "
        "happened. A lift of 2× means it is twice as common in weeks with that outcome."
    )
    chart = alt.Chart(diag).mark_bar(cornerRadiusEnd=4, color=BLUE).encode(
        y=alt.Y("driver:N", title=None, sort="-x"),
        x=alt.X("lift:Q", title="Lift: P(driver | outcome) ÷ P(driver)"),
        tooltip=[
            "driver:N", "category:N",
            alt.Tooltip("prior:Q", title="Usual probability", format=".1%"),
            alt.Tooltip("posterior:Q", title="Given the outcome", format=".1%"),
            alt.Tooltip("lift:Q", title="Lift", format=".2f"),
        ],
    )
    rule = alt.Chart(pd.DataFrame({"x": [1]})).mark_rule(strokeDash=[4, 4]).encode(x="x:Q")
    st.altair_chart((chart + rule).configure(background="transparent"),
                    alt="Late deliveries, disruptions and quality failures are the strongest signals behind a shortage")
    st.caption("Mitigations sit left of the dashed line at 1×: they are less common in shortage weeks, because they "
               "prevent them.")
    ui.equations([
        (r"P(X = x \mid O = \text{yes}) = \frac{P(O = \text{yes} \mid X = x)\, P(X = x)}{P(O = \text{yes})}"
         r"\qquad \text{lift}(x) = \frac{P(X = x \mid O = \text{yes})}{P(X = x)}",
         "Bayes' rule run backwards from the observed outcome $O$; a lift above 1 means the state is "
         "over-represented when the outcome happens."),
    ])
root_diag = diag[diag["variable"].isin(bn.RISK_DRIVERS)].iloc[0]
ui.takeaway(
    f"Among the risk drivers, **{root_diag['driver'].lower()}** is the most over-represented when a "
    f"{net.BN_LABELS[outcome].lower()} is observed: {root_diag['prior']:.1%} of weeks normally, "
    f"{root_diag['posterior']:.1%} given the outcome ({root_diag['lift']:.1f}×)."
)

# --- Hand-off and scenarios -------------------------------------------------------------------
with ui.section("Forecast", "Next 52 weeks, base and pessimistic", icon=":material/forward:"):
    st.markdown(
        "For each supplier the network turns today's risk picture into a **weekly disruption probability for the "
        "next 52 weeks**: the hand-off to the Monte Carlo. Geopolitical, regulatory, financial, audit and "
        "utilization states follow Markov chains fitted to each supplier's history, so an unusual state drifts "
        "back toward normal; natural hazards follow the share of hazard weeks in each calendar month. The "
        "**pessimistic** scenario holds every driver at its worst state all year for the chosen suppliers."
    )
    stressed = st.pills("Pessimistic for", net.SUPPLIERS, selection_mode="multi", default=["SUP_INT"],
                        format_func=lambda s: SUPPLIER_NAMES[s], key="pessimistic")
    p_pess, _, summ_pess = handoff(bn.pessimistic_overrides(stressed) if stressed else None)
    table = summary.merge(summ_pess[["supplier_id", "p_disruption_year"]], on="supplier_id", suffixes=("", "_pess"))
    table = table.assign(supplier=table["supplier_id"].map(SUPPLIER_NAMES))
    st.dataframe(
        table, hide_index=True,
        column_order=["supplier", "geopolitical_risk", "regulatory_risk", "financial_stress", "quality_audit",
                      "p_disruption_wk_avg", "p_disruption_year", "p_disruption_year_pess", "p_quality_failure_avg"],
        column_config={
            "supplier": "Supplier",
            "geopolitical_risk": "Geopolitical now",
            "regulatory_risk": "Regulatory now",
            "financial_stress": "Financial stress now",
            "quality_audit": "Last audit",
            "p_disruption_wk_avg": st.column_config.NumberColumn("Avg weekly P(disruption)", format="percent"),
            "p_disruption_year": st.column_config.ProgressColumn("P(≥1 disruption), base", format="percent",
                                                                 min_value=0, max_value=1),
            "p_disruption_year_pess": st.column_config.ProgressColumn("P(≥1 disruption), pessimistic",
                                                                      format="percent", min_value=0, max_value=1),
            "p_quality_failure_avg": st.column_config.NumberColumn("Avg P(lot rejected)", format="percent"),
        },
        alt="Base and pessimistic disruption probabilities per supplier for the next 52 weeks",
    )
    weekly = (
        p_dis.rename(index=SUPPLIER_NAMES).T.assign(week_start=pd.date_range(net.HORIZON_START, periods=p_dis.shape[1], freq="7D"))
        .melt(id_vars="week_start", var_name="supplier", value_name="p")
    )
    chart = alt.Chart(weekly).mark_line(strokeWidth=2).encode(
        x=alt.X("week_start:T", title="Week"),
        y=alt.Y("p:Q", title="P(disruption starts that week), base", axis=alt.Axis(format="%")),
        color=alt.Color("supplier:N", title="Supplier", legend=alt.Legend(orient="bottom")),
        tooltip=["supplier:N", alt.Tooltip("week_start:T", title="Week"), alt.Tooltip("p:Q", format=".1%")],
    )
    st.altair_chart(chart.configure(background="transparent"),
                    alt="Weekly disruption probability per supplier for the next 52 weeks; hazard seasons show as peaks")
    ui.equations([
        (r"\hat{P}_{jk} = \frac{n_{jk} + \alpha}{\sum_{l} (n_{jl} + \alpha)}, \quad \alpha = 0.5"
         r"\qquad \boldsymbol{\pi}_{t+1} = \boldsymbol{\pi}_{t} \hat{P}, \quad \boldsymbol{\pi}_0 = \text{today's state}",
         "Each driver is a Markov chain: $n_{jk}$ counts the supplier's own week-to-week moves from state $j$ to "
         "$k$ (with additive smoothing $\\alpha$), and $\\boldsymbol{\\pi}_t$ is the forecast distribution $t$ weeks ahead. "
         "Natural hazard instead uses the share of hazard weeks in that calendar month."),
        (r"p_{t} = \sum_{\mathbf{x}} P(D = \text{yes} \mid \mathbf{x}) \prod_{d} \pi_{t,d}(x_d)"
         r"\qquad P(\geq 1 \text{ disruption in 52 weeks}) = 1 - \prod_{t=1}^{52} (1 - p_t)",
         "The weekly hand-off to the Monte Carlo averages the learned table over the driver forecasts, treating "
         "the drivers' forecasts as independent; the yearly figure treats weeks as independent."),
    ])
    st.page_link("pages/7_Monte_Carlo.py", label="See what these probabilities mean for supply", icon=":material/casino:")
ui.takeaway(
    f"**{SUPPLIER_NAMES[top['supplier_id']]}** is the most likely to be disrupted next year: "
    f"{top['p_disruption_year']:.0%} chance of at least one disruption, starting from geopolitical risk "
    f"*{top['geopolitical_risk']}* and regulatory risk *{top['regulatory_risk']}* today."
)

# --- Validation -----------------------------------------------------------------------------
with ui.section("Validation", "Checked against the ground truth and a held-out year", icon=":material/verified:"):
    well = cmp[cmp["n_rows"] >= 100]
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Learned vs. true probabilities**")
        base = alt.Chart(cmp.assign(variable=cmp["variable"].map(net.BN_LABELS)))
        points = base.mark_circle(opacity=0.8, stroke="white", strokeWidth=1).encode(
            x=alt.X("true_p_yes:Q", title="True probability", axis=alt.Axis(format="%")),
            y=alt.Y("p_yes:Q", title="Learned probability", axis=alt.Axis(format="%")),
            size=alt.Size("n_rows:Q", title="Training rows", scale=alt.Scale(range=[40, 400])),
            color=alt.Color("variable:N", title="Variable", legend=alt.Legend(orient="bottom", columns=2)),
            tooltip=["variable:N", "condition:N", alt.Tooltip("n_rows:Q", title="Training rows"),
                     alt.Tooltip("true_p_yes:Q", title="True", format=".1%"),
                     alt.Tooltip("p_yes:Q", title="Learned", format=".1%")],
        )
        diagonal = alt.Chart(pd.DataFrame({"v": [0, 1]})).mark_line(strokeDash=[4, 4], color="gray").encode(x="v:Q", y="v:Q")
        st.altair_chart((diagonal + points).configure(background="transparent"),
                        alt="Learned probabilities sit close to the true ones, especially where data is plentiful")
        st.caption(f"{len(cmp)} table entries. Points on the dashed line are recovered exactly; larger points have "
                   "more data behind them.")
    with right:
        st.markdown(f"**Held-out year: forecasts for {pred['week_start'].min()[:4]}**")
        st.caption(
            "Refit on the first four years only, then forecast P(disruption starts) for every supplier-week of the "
            "fifth from its observed drivers. The **Brier score** is the mean squared error of a probability "
            "forecast (lower is better); the skill score compares it with always forecasting the training base rate."
        )
        with st.container(horizontal=True):
            st.metric("Brier score", f"{scores['brier']:.4f}", border=True)
            st.metric("Base-rate forecast", f"{scores['brier_base_rate']:.4f}", border=True)
            st.metric("Skill score", f"{scores['skill']:+.1%}", border=True,
                      help="1 − Brier ÷ base-rate Brier. Above 0 beats the base rate.")
        cal = bn.calibration(pred)
        cal_chart = alt.Chart(cal).mark_circle(size=140, color=BLUE, stroke="white", strokeWidth=2).encode(
            x=alt.X("predicted:Q", title="Mean forecast probability", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 0.15])),
            y=alt.Y("observed:Q", title="Observed rate", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 0.15])),
            tooltip=["bin:N", alt.Tooltip("predicted:Q", format=".1%"), alt.Tooltip("observed:Q", format=".1%"),
                     alt.Tooltip("n:Q", title="Supplier-weeks"), alt.Tooltip("events:Q", title="Disruptions")],
        )
        diag_line = alt.Chart(pd.DataFrame({"v": [0, 0.15]})).mark_line(strokeDash=[4, 4], color="gray").encode(x="v:Q", y="v:Q")
        st.altair_chart((diag_line + cal_chart).configure(background="transparent"),
                        alt="Calibration of held-out forecasts: binned forecasts against observed disruption rates")
    ui.equations([
        (r"\mathrm{BS} = \frac{1}{N} \sum_{w=1}^{N} (p_w - y_w)^2 \qquad "
         r"\mathrm{BSS} = 1 - \frac{\mathrm{BS}}{\mathrm{BS}_{\text{base}}}",
         "Brier score over the $N$ held-out supplier-weeks, and the skill score against a constant forecast at the "
         "training base rate (above 0 beats it)."),
    ])
ui.takeaway(
    f"Where the data is plentiful (≥100 training rows) the learned probabilities are within "
    f"{well['abs_error'].max():.1%} of the truth. On the held-out year the network's forecasts "
    + (f"beat a constant base-rate forecast by {scores['skill']:.0%} (Brier skill)" if scores["skill"] > 0
       else f"did not beat a constant base-rate forecast (Brier skill {scores['skill']:.0%})")
    + f", with only {scores['events']} disruptions to score, so the held-out check is noisy.",
)

ui.up_next("pages/6_Bayesian_Network.py")
ui.data_sources_footer()
