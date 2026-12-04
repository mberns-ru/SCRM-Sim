import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import ui
from app_data import SUPPLIER_NAMES, mc_validation, run_monte_carlo, safety_stock_sweep, stress_test
from risk import monte_carlo as mc
from risk import network as net

SCENARIO_NAMES = [s.name for s in mc.SCENARIOS]
# One color per scenario, fixed. The scenario lines overlap, so every pair must be distinguishable:
# the baseline is a neutral dark reference line and the three mitigations use blue, ochre and rose,
# which pass the all-pairs colorblind check (blue/lavender and terracotta/rose do not).
SCENARIO_COLORS = dict(zip(SCENARIO_NAMES, ["#1D2622", "#2B7BA8", "#B08A12", "#C04F7E"]))
SCALE = alt.Scale(domain=SCENARIO_NAMES, range=list(SCENARIO_COLORS.values()))
GRAY = "#8A938E"


def money(x: float) -> str:
    return f"${x / 1e6:,.1f}M"


ui.page_header(
    "Monte Carlo simulation",
    f"The simulation plays the {net.PRODUCT} network forward **one week at a time for the next 52 weeks**, "
    "thousands of times. Each run draws its own supplier disruptions, lead times, rejected lots and patient "
    "demand, so together the runs show the *range* of outcomes, including bad years, not just the average. "
    "Disruption and reject probabilities come from the Bayesian network; lead times, disruption lengths and "
    "demand are fitted from five years of history. The design follows Schmitt & Singh (2009).",
)

# --- Controls -------------------------------------------------------------------------------
with ui.section("Inputs", "Risk assumptions", icon=":material/tune:"):
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    with left:
        shocked = st.pills(
            "Hold geopolitical risk at *high* all year for",
            net.SUPPLIERS, selection_mode="multi", format_func=lambda s: SUPPLIER_NAMES[s], key="shocked",
            help="Sets the Bayesian network's geopolitical driver to high for these suppliers, recomputes their "
            "disruption probabilities and reruns every scenario.",
        )
    with right:
        n_runs = st.segmented_control("Runs per scenario", [1000, 5000], default=5000, required=True,
                                      format_func=lambda n: f"{n:,}", key="n_runs")
    st.page_link("pages/6_Bayesian_Network.py", label="See where the disruption probabilities come from",
                 icon=":material/hub:")

results, summary, inputs = run_monte_carlo(tuple(shocked), n_runs)
summary = summary.set_index("scenario")
base = summary.loc["Baseline"]

ui.kpi_row(
    [
        ("Expected fill rate", f"{base['fill_rate_mean']:.1%}",
         f"Share of patient demand served from stock in the week it arises, averaged over runs "
         f"(± {base['fill_rate_se']:.2%} standard error).", ":material/inventory_2:"),
        ("P(at least one stockout)", f"{base['p_any_stockout']:.0%}",
         "Share of runs with at least one week of unmet demand.", ":material/remove_shopping_cart:"),
        ("Expected patient-weeks lost", f"{base['patient_weeks_lost_mean']:,.0f}",
         f"Packs never delivered × {net.PATIENT_WEEKS_PER_PACK} weeks of therapy per pack.", ":material/personal_injury:"),
        ("Revenue at risk (95% VaR)", money(base["revenue_at_risk_var95"]),
         "Value at risk: in 1 run out of 20, lost sales exceed this amount.", ":material/payments:"),
    ]
)
ui.takeaway(
    f"With today's network, the baseline year serves {base['fill_rate_mean']:.1%} of demand on time on average, "
    f"but {base['p_any_stockout']:.0%} of simulated years have at least one stockout week, and in the worst 5% "
    f"of years lost sales average {money(base['revenue_at_risk_cvar95'])} (CVaR, the mean beyond the VaR)."
)

# --- Scenarios ------------------------------------------------------------------------------
sweep = safety_stock_sweep()
with ui.section("Mitigation", "Which mitigation buys the most risk reduction?", icon=":material/compare_arrows:"):
    st.markdown(
        "All scenarios use the same random draws (common random numbers), so differences come from the "
        "mitigation, not from luck. Mitigations follow Wang & Jie (2019): flexibility (a second source), "
        "redundancy (safety stock) and visibility.\n\n"
        + "\n".join(f"- **{sc.name}:** {sc.description}" for sc in mc.SCENARIOS)
    )
    table = summary.reset_index()
    for col in ["revenue_at_risk_mean", "revenue_at_risk_var95", "revenue_at_risk_cvar95", "inventory_value_mean"]:
        table[col + "_m"] = table[col] / 1e6
    st.dataframe(
        table, hide_index=True,
        column_order=["scenario", "fill_rate_mean", "fill_rate_p5", "weeks_below_95", "min_weekly_fill_mean",
                      "p_any_stockout", "patient_weeks_lost_mean", "revenue_at_risk_mean_m", "revenue_at_risk_var95_m",
                      "revenue_at_risk_cvar95_m", "inventory_value_mean_m"],
        column_config={
            "scenario": st.column_config.TextColumn("Scenario", pinned=True),
            "fill_rate_mean": st.column_config.NumberColumn("Fill rate", format="percent"),
            "fill_rate_p5": st.column_config.NumberColumn("Fill rate, bad year (P5)", format="percent",
                                                          help="5% of runs do worse than this."),
            "weeks_below_95": st.column_config.NumberColumn("Weeks below 95%", format="percent",
                                                            help="Share of weeks whose fill rate is under 95%."),
            "min_weekly_fill_mean": st.column_config.NumberColumn("Worst week", format="percent",
                                                                  help="Lowest weekly fill rate in the year, averaged over runs."),
            "p_any_stockout": st.column_config.ProgressColumn("P(any stockout)", format="percent", min_value=0, max_value=1),
            "patient_weeks_lost_mean": st.column_config.NumberColumn("Patient-weeks lost", format="localized"),
            "revenue_at_risk_mean_m": st.column_config.NumberColumn("Expected lost sales ($M)", format="%.1f"),
            "revenue_at_risk_var95_m": st.column_config.NumberColumn("95% VaR ($M)", format="%.1f"),
            "revenue_at_risk_cvar95_m": st.column_config.NumberColumn("95% CVaR ($M)", format="%.1f"),
            "inventory_value_mean_m": st.column_config.NumberColumn("Avg inventory held ($M)", format="%.1f",
                                                                    help="Working capital tied up in the network."),
        },
        alt="Risk metrics for each mitigation scenario",
    )
    ui.equations([
        (r"f_{r,t} = 1 - \frac{U_{r,t}}{D_{r,t}} \qquad F_r = 1 - \frac{\sum_t U_{r,t}}{\sum_t D_{r,t}}",
         "Weekly and yearly fill rate of run $r$: $D$ is patient demand and $U$ the demand not served in the week it "
         "arose."),
        (r"L_r = c \sum_t \ell_{r,t} \qquad \mathrm{VaR}_{95} = Q_{0.95}(L) \qquad "
         r"\mathrm{CVaR}_{95} = \mathbb{E}\left[L \mid L \geq \mathrm{VaR}_{95}\right]",
         f"Lost sales: lost packs $\\ell$ times the pack price $c$ = \\${net.PACK_PRICE_USD:,}; VaR is the 95th "
         "percentile across runs and CVaR the mean of the worst 5%."),
        (r"\widehat{\mathrm{SE}}(\bar{F}) = \frac{s_F}{\sqrt{R}}",
         "Monte Carlo standard error of the mean fill rate over $R$ runs; it shrinks as runs increase."),
    ])

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**How likely is a large loss?**")
        probs = np.linspace(0, 0.5, 101)
        curves = pd.concat(
            pd.DataFrame({"scenario": name, "p_exceed": probs, "loss_m": np.quantile(r["revenue_lost"], 1 - probs) / 1e6})
            for name, r in results.items()
        )
        chart = alt.Chart(curves).mark_line(strokeWidth=2, interpolate="step-after").encode(
            x=alt.X("loss_m:Q", title="Lost sales over 52 weeks ($M)"),
            y=alt.Y("p_exceed:Q", title="Chance of losing more", axis=alt.Axis(format="%")),
            color=alt.Color("scenario:N", title="Scenario", scale=SCALE, legend=alt.Legend(orient="bottom", columns=2)),
            tooltip=["scenario:N", alt.Tooltip("loss_m:Q", title="Lost sales ($M)", format=".1f"),
                     alt.Tooltip("p_exceed:Q", title="Chance of exceeding", format=".0%")],
        )
        st.altair_chart(chart.configure(background="transparent"),
                        alt="Loss exceedance curves for each scenario")
        st.caption("Read across: how likely each scenario is to lose more than a given amount.")
    with right:
        st.markdown("**Risk reduced vs. inventory held**")
        trade = table[["scenario", "inventory_value_mean_m", "revenue_at_risk_mean_m"]]
        sw = sweep.assign(inventory_m=sweep["inventory_value_mean"] / 1e6, loss_m=sweep["revenue_at_risk_mean"] / 1e6)
        curve = alt.Chart(sw).encode(
            x=alt.X("inventory_m:Q", title="Avg inventory held ($M)", scale=alt.Scale(zero=False)),
            y=alt.Y("loss_m:Q", title="Expected lost sales ($M)"),
            tooltip=[alt.Tooltip("safety_stock_wk:Q", title="Safety stock (weeks)"),
                     alt.Tooltip("inventory_m:Q", title="Inventory ($M)", format=".1f"),
                     alt.Tooltip("loss_m:Q", title="Expected lost sales ($M)", format=".2f")],
        )
        curve_chart = (curve.mark_line(color=GRAY, strokeDash=[4, 3], strokeWidth=2)
                       + curve.mark_circle(color=GRAY, size=40)
                       + curve.mark_text(color=GRAY, dy=-10, fontSize=11).encode(text=alt.Text("safety_stock_wk:Q", format="d")))
        pts = alt.Chart(trade).encode(
            x="inventory_value_mean_m:Q", y="revenue_at_risk_mean_m:Q",
            color=alt.Color("scenario:N", scale=SCALE, legend=None),
            tooltip=["scenario:N", alt.Tooltip("inventory_value_mean_m:Q", title="Inventory ($M)", format=".1f"),
                     alt.Tooltip("revenue_at_risk_mean_m:Q", title="Expected lost sales ($M)", format=".2f")],
        )
        chart = curve_chart + pts.mark_circle(size=150, stroke="white", strokeWidth=2) + pts.mark_text(
            align="left", dx=10, dy=6, color="#1D2622").encode(text="scenario:N")
        st.altair_chart(chart.configure(background="transparent"),
                        alt="Dual sourcing reduces expected lost sales for less inventory than the safety-stock curve")
        st.caption("Gray dashed curve: finished-goods safety stock swept from 2 to 8 weeks (labels are weeks). "
                   "Lower is less risk; further right ties up more working capital.")

# Best mitigation by expected lost sales, and how much safety stock would match it.
mit = summary.drop("Baseline")
best = mit["revenue_at_risk_mean"].idxmin()
match = sweep[sweep["revenue_at_risk_mean"] <= summary.loc[best, "revenue_at_risk_mean"]]
match_text = (f"Safety stock alone needs {int(match['safety_stock_wk'].iloc[0])} weeks to match it, holding "
              f"{money(match['inventory_value_mean'].iloc[0])} of inventory." if len(match) else
              "Even 8 weeks of safety stock does not match it.")
ui.takeaway(
    f"**{best}** cuts expected lost sales the most: from {money(base['revenue_at_risk_mean'])} to "
    f"{money(summary.loc[best, 'revenue_at_risk_mean'])} a year, with {money(summary.loc[best, 'inventory_value_mean'])} "
    f"of inventory on hand against {money(base['inventory_value_mean'])} today. {match_text}"
)

# --- Stress test -----------------------------------------------------------------------------
with ui.section("Stress test", "What if the key supplier goes down?", icon=":material/bolt:"):
    st.markdown(
        f"A forced outage on top of the normal random risk, starting in week {mc.STRESS_START_WK + 1}. Each run "
        "is compared with the same run without the outage, so the difference is the damage the outage causes. "
        "**Time to impact** is the weeks from the outage starting to the first shortage it causes; **time to "
        "recover** is the weeks until the last one."
    )
    c1, c2, c3 = st.columns([1, 2, 2], vertical_alignment="bottom")
    with c1:
        st_sup = st.selectbox("Supplier", ["SUP_INT", "SUP_API_A", "SUP_EXC", "SUP_PKG"], format_func=lambda s: SUPPLIER_NAMES[s])
    with c2:
        st_weeks = st.slider("Outage length (weeks)", 2, 20, mc.STRESS_WEEKS)
    with c3:
        st_sc = st.segmented_control("Network", ["Baseline", "Dual-source intermediate"], default="Baseline",
                                     required=True, key="stress_sc")
    stt = stress_test(st_sc, st_sup, st_weeks)
    with st.grid(4, gap="small"):
        for label, value, help_ in [
            ("P(outage causes a shortage)", f"{stt['p_shortage']:.0%}", "Share of runs with extra unmet demand."),
            ("Time to impact", "–" if np.isnan(stt["time_to_impact_wk"]) else f"{stt['time_to_impact_wk']:.0f} weeks",
             "Median, over runs with a shortage, from the outage starting."),
            ("Time to recover", "–" if np.isnan(stt["time_to_recover_wk"]) else f"{stt['time_to_recover_wk']:.0f} weeks",
             "Median weeks from the outage starting to the last shortage it causes."),
            ("Extra lost sales", money(stt["extra_revenue_lost_mean"]), "Average over all runs."),
        ]:
            with ui.surface("muted", height="stretch"):
                st.metric(label, value, help=help_)
    weeks = pd.date_range(net.HORIZON_START, periods=inputs.horizon, freq="7D")
    lines = pd.concat([
        pd.DataFrame({"week": weeks, "fill": stt["weekly_fill_ref"], "run": "Without the outage"}),
        pd.DataFrame({"week": weeks, "fill": stt["weekly_fill_hit"], "run": f"{st_sup} down {st_weeks} weeks"}),
    ])
    band = pd.DataFrame({"start": [weeks[mc.STRESS_START_WK]], "end": [weeks[min(mc.STRESS_START_WK + st_weeks, len(weeks) - 1)]]})
    chart = (
        alt.Chart(band).mark_rect(color="#E3E0D9", opacity=0.6).encode(x="start:T", x2="end:T")
        + alt.Chart(lines).mark_line(strokeWidth=2).encode(
            x=alt.X("week:T", title="Week"),
            y=alt.Y("fill:Q", title="Average weekly fill rate", axis=alt.Axis(format="%"),
                    # Fixed 60-100% so the axis stays put as the controls change; only when a line dips
                    # below 60% does the floor drop, to the next 10% below the lowest point.
                    scale=alt.Scale(domain=[min(0.6, np.floor(lines["fill"].min() * 10) / 10), 1], nice=False)),
            color=alt.Color("run:N", title=None, scale=alt.Scale(range=[GRAY, ui.CAUSE_COLORS[1]]),
                            legend=alt.Legend(orient="bottom")),
            tooltip=["run:N", alt.Tooltip("week:T", title="Week"), alt.Tooltip("fill:Q", title="Fill rate", format=".1%")],
        )
    )
    st.altair_chart(chart.configure(background="transparent"),
                    alt="Average weekly fill rate with and without the forced outage; the shaded band is the outage")
    st.caption(
        "About 15 weeks of stock sit between the intermediate supplier and patients (material, API, drug product "
        "and finished goods, plus 7 weeks at sea), so an outage on its own is absorbed. The damage comes later, when "
        "the network is still rebuilding stock and the next disruption hits: risk depends on the inventory on hand "
        "when a disruption strikes."
        + (f" On the dual-source network the backup can make {inputs.capacity['SUP_INT_B']:,.0f} packs a week "
           f"against average demand of about {inputs.demand['mean'].mean():,.0f} "
           f"({inputs.capacity['SUP_INT_B'] / inputs.demand['mean'].mean():.0%}), is a 2-week road trip away instead "
           f"of 7 weeks at sea, and reaches that volume {mc.BACKUP_START_WK + mc.BACKUP_RAMP_WK} weeks after the "
           "outage starts. The remaining gap draws the buffer down slowly, so only long outages cause a shortage. "
           "The backup's capacity and ramp-up are assumptions, not fitted from data."
           if st_sc != "Baseline" and st_sup == "SUP_INT" else "")
    )
    ui.equations([
        (r"r(w) = \min\left(1, \max\left(0, \frac{w - w_0}{w_r}\right)\right)"
         r"\qquad x_{b,t} = \min\Big(g_t,\; \big(K_b - s_{b,t}\big)\, r(w_t)\Big)",
         f"Backup ramp-up: $w$ weeks after its partner goes down, the other source ships extra volume $x$ to fill "
         f"the gap $g$, up to its spare capacity (capacity $K$ minus its normal share $s$), after a start delay "
         f"$w_0$ = {mc.BACKUP_START_WK} and a linear ramp of $w_r$ = {mc.BACKUP_RAMP_WK} weeks."),
        (r"\Delta U_{r,t} = U^{\text{outage}}_{r,t} - U^{\text{ref}}_{r,t}"
         r"\qquad \text{impact}_r = \min\{t : \Delta U_{r,t} > 0\} - t_0",
         "The outage's damage is the paired difference from the same run without it (common random numbers); time "
         "to recover is the last such week, both measured from the outage start $t_0$."),
    ])
ui.takeaway(
    f"A {st_weeks}-week outage at {SUPPLIER_NAMES[st_sup]} causes a shortage in {stt['p_shortage']:.0%} of simulated "
    f"years on the {st_sc.lower()} network"
    + (f", typically {stt['time_to_impact_wk']:.0f} weeks after it starts, costing {money(stt['extra_revenue_lost_mean'])} "
       "in lost sales on average." if stt["p_shortage"] > 0 and not np.isnan(stt["time_to_impact_wk"]) else ".")
)

# --- Scenario detail ----------------------------------------------------------------------
with ui.section("Detail", "Inside one scenario", icon=":material/zoom_in:"):
    chosen = st.segmented_control("Scenario", SCENARIO_NAMES, default="Baseline", required=True, key="detail")
    r = results[chosen]
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("**Finished-goods cover at the distribution centers**")
        cover = r["weeks_of_cover"]
        q = np.quantile(cover, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
        fan = pd.DataFrame({"week": weeks, "p5": q[0], "p25": q[1], "p50": q[2], "p75": q[3], "p95": q[4]})
        fb = alt.Chart(fan).encode(x=alt.X("week:T", title="Week"))
        color = SCENARIO_COLORS[chosen]
        chart = (
            fb.mark_area(opacity=0.15, color=color).encode(y=alt.Y("p5:Q", title="Weeks of demand on hand"), y2="p95:Q")
            + fb.mark_area(opacity=0.3, color=color).encode(y="p25:Q", y2="p75:Q")
            + fb.mark_line(strokeWidth=2, color=color).encode(
                y="p50:Q",
                tooltip=[alt.Tooltip("week:T", title="Week"), alt.Tooltip("p50:Q", title="Median", format=".1f"),
                         alt.Tooltip("p25:Q", title="P25", format=".1f"), alt.Tooltip("p5:Q", title="P5", format=".1f")],
            )
        )
        st.altair_chart(chart.configure(background="transparent"),
                        alt=f"{chosen}: median weeks of cover with 50% and 90% bands")
        st.caption("Line: median run. Dark band: middle 50% of runs. Light band: middle 90%. Zero means a stockout.")
    with right:
        st.markdown("**Distribution of the year's fill rate**")
        hist = pd.DataFrame({"fill": r["fill_rate"]})
        chart = alt.Chart(hist).mark_bar(color=SCENARIO_COLORS[chosen], cornerRadiusEnd=2).encode(
            x=alt.X("fill:Q", bin=alt.Bin(maxbins=30), title="Fill rate over the year", axis=alt.Axis(format="%")),
            y=alt.Y("count():Q", title="Runs"),
            tooltip=[alt.Tooltip("fill:Q", bin=alt.Bin(maxbins=30), title="Fill rate", format=".1%"),
                     alt.Tooltip("count():Q", title="Runs")],
        )
        st.altair_chart(chart.configure(background="transparent"), alt=f"{chosen}: histogram of yearly fill rate")

    # Full width under both charts, so every column is readable.
    drivers = mc.stockout_drivers(r)
    drivers = drivers[drivers["active"]].assign(supplier=lambda d: d["supplier_id"].map(SUPPLIER_NAMES))
    st.markdown("**Which supplier drives the stockouts?**")
    st.dataframe(
        drivers, hide_index=True, width="stretch",
        column_order=["supplier", "disrupted_wk_stockout_runs", "disrupted_wk_other_runs", "gap_wk"],
        column_config={
            "supplier": "Supplier",
            "disrupted_wk_stockout_runs": st.column_config.NumberColumn("Weeks down, stockout runs", format="%.1f"),
            "disrupted_wk_other_runs": st.column_config.NumberColumn("Weeks down, other runs", format="%.1f"),
            "gap_wk": st.column_config.NumberColumn("Gap", format="%.1f"),
        },
        alt="Average weeks each supplier was disrupted, in runs with and without a stockout",
    )
    st.caption("A large gap means the supplier was down much longer in runs that ended in a stockout.")

# --- Validation -----------------------------------------------------------------------------
checks = mc_validation()
with ui.section("Validation", "How the simulation is checked", icon=":material/verified:"):
    st.dataframe(
        checks.assign(status=checks["passed"].map({True: "✅ Pass", False: "❌ Fail"})), hide_index=True,
        column_order=["status", "check", "result", "expected"],
        column_config={"status": "Status", "check": "Check", "result": "Result", "expected": "Expected"},
        alt="Monte Carlo validation checks and whether each passed",
    )
    d = inputs.demand
    st.markdown(
        f"""
**Method and assumptions**
- **Network:** four purchased materials, then API, drug product and finished goods. Each site produces up to
  an order-up-to level (lead time + review period + safety stock), limited by capacity and by the inputs on
  hand. Inputs are consumed 1:1 in pack equivalents.
- **Disruptions:** each week a supplier that is not already down starts a disruption with the Bayesian
  network's probability for that supplier and week. Durations are lognormal by cause, fitted from
  {inputs.durations['n_events']} episodes; suppliers in the visibility program recover in
  {inputs.durations['vis_mult']:.0%} of the time.
- **Backup recovery (assumption):** when one source of a dual-sourced material goes down, the other ships extra
  volume only after {mc.BACKUP_START_WK} weeks, ramping to its spare capacity over {mc.BACKUP_RAMP_WK} more weeks.
- **Patients (assumption):** of the demand not met in a week, {mc.BACKORDER_SHARE:.0%} waits one week
  (a backorder) and the rest is lost; a backorder still unmet a week later is lost too. Patient-weeks lost and
  lost sales count lost packs only. A pack is {net.PATIENT_WEEKS_PER_PACK} weeks of therapy and sells for
  ${net.PACK_PRICE_USD:,}.
- **Quality:** each shipment is rejected in full with the network's lot-rejection probability.
- **Lead times:** lognormal per lane, fitted from on-time-in-full shipments.
- **Demand:** log-linear trend + yearly cycle fitted to history; weekly noise σ = {d['sigma']:.3f} (log scale);
  spikes of {d['spike_mult']:.2f}× in {d['spike_p']:.1%} of weeks.
- **Second sources outside the model:** SUP_EXC and SUP_PKG are dual sourced in the history (their
  disruptions rarely make deliveries late), but their second sources are not nodes in the network, so here
  they ship 100% of their material and a disruption there is a full loss of that input: a conservative
  simplification.
- **Not modelled yet:** transport-lane and port disruptions (the history has none to fit, so they would be
  assumptions), manufacturing-site outages, allocation between distribution centers, and the cost of
  qualifying the backup supplier.
"""
    )
    ui.equations([
        (r"\log \mu_t = \beta_0 + \beta_1 t + \beta_2 \sin\tfrac{2\pi t}{52} + \beta_3 \cos\tfrac{2\pi t}{52}"
         r"\qquad D_{r,t} = \mu_t\, \varepsilon_{r,t}\, J_{r,t}, \quad"
         r"\varepsilon \sim \mathrm{LogNormal}\!\left(-\tfrac{\sigma^2}{2}, \sigma\right)",
         "Demand: log-linear trend and yearly cycle fitted by least squares (spikes excluded); mean-one lognormal "
         "noise, and a spike multiplier $J$ with the historical spike frequency."),
        (r"S_{r,s,t} \sim \mathrm{Bernoulli}(p_{s,t}) \qquad "
         r"\log T = \mu_{c} + \gamma\, v_s + \sigma_T z, \quad z \sim \mathcal{N}(0,1), \quad c \sim \mathrm{Cat}(\boldsymbol{\pi})",
         "A supplier that is up starts a disruption with the Bayesian network's weekly probability $p_{s,t}$; its "
         "length $T$ is lognormal by cause $c$ (cause mix $\\boldsymbol{\\pi}$ from history), shortened by "
         "$e^{\\gamma}$ for suppliers in the visibility program ($v_s = 1$)."),
        (r"S^{*}_{b} = \bar{D}\,(L_b + R_b + SS_b) \qquad "
         r"q_{b,t} = \min\!\Big(\max\big(0,\, S^{*}_{b} - I_{b,t} - O_{b,t}\big),\; K,\; \min_{i \in \text{inputs}} I_{i,t}\Big)",
         "Order-up-to policy for each buffer $b$: target $S^*$ covers lead time $L$, review period $R$ and safety "
         "stock $SS$ (weeks of mean demand $\\bar D$); a site makes $q$ up to the shortfall against on-hand $I$ plus "
         "on-order $O$, limited by capacity $K$ and inputs on hand (1:1)."),
        (r"a_t = \min(I^{FG}_t, B_t) \qquad U_t = D_t - \min(I^{FG}_t - a_t,\, D_t) \qquad "
         r"B_{t+1} = \beta\, U_t \qquad \ell_t = (1 - \beta)\, U_t + (B_t - a_t)",
         f"Waiting patients $B$ are served first ($a$ of them from finished goods $I^{{FG}}$), then this week's demand; of the unmet demand $U$ a share "
         f"$\\beta$ = {mc.BACKORDER_SHARE:.0%} waits one week and the rest is lost ($\\ell$), as is any backorder "
         "still unmet."),
    ], title="Simulation equations")
ui.takeaway(
    f"{int(checks['passed'].sum())} of {len(checks)} checks pass: fitted lead times and demand match the ground "
    "truth, the network serves all demand when nothing goes wrong, average stock matches the inventory policy, "
    "and the estimates are stable as the number of runs grows.",
    title="Validation",
)

ui.up_next("pages/7_Monte_Carlo.py")
ui.data_sources_footer()
