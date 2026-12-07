"""Scenario simulator: pick or build a threat, see how it spreads through the network week by week, and
apply the mitigation the simulation recommends. The logic is in risk/simulator.py; this page only lays out."""

from datetime import date, timedelta

import altair as alt
import pandas as pd
import streamlit as st

import network_view
import ui
from app_data import SIM_RUNS, SUPPLIER_NAMES, evaluate_plan, handoff, recommended_path, simulate_plan
from risk import bayes_net as bn
from risk import monte_carlo as mc
from risk import network as net
from risk import simulator as sim

PAGE = "pages/9_Simulator.py"
SHORT = {
    "expected": "Expected year",
    "china_escalation": "China escalation",
    "shanghai_lockdown": "Shanghai lockdown",
    "fda_hold": "FDA import alerts",
    "excipient_failure": "Excipient failure",
    "perfect_storm": "Perfect storm",
}
PLAN_COLORS = {"No mitigation": "#1D2622", "Current plan": "#2B7BA8"}
H = 52
FRAME_SECONDS = 0.45  # animation speed: one week per frame
FORECAST = "forecast"  # driver left to its Markov-chain forecast
# Steps of the network the custom controls cover, upstream first: suppliers (risk drivers and an
# outage) and manufacturing sites (an outage; the Bayesian network models supplier risk only).
CUSTOM_NODES = [*net.SUPPLIERS, *net.SITES]
CUSTOM_DRIVERS = [d for d in bn.RISK_DRIVERS]  # the six risk drivers; mitigations are left to the recommender


def money(x: float) -> str:
    return f"${x / 1e6:,.1f}M"


def week_date(w: int) -> date:
    """Monday of week w (0-based) of the forecast year."""
    return date.fromisoformat(net.HORIZON_START) + timedelta(weeks=w)


def node_label(node: str) -> str:
    return SUPPLIER_NAMES.get(node, node)


# --- Plan state: the mitigations applied so far, one list per threat ---------------------------
def plans() -> dict:
    return st.session_state.setdefault("sim_plans", {})


def apply_mitigation(threat_key: str, name: str) -> None:
    plan = plans().setdefault(threat_key, [])
    if name not in plan:
        plan.append(name)
        st.session_state["sim_applied_msg"] = name


def undo(threat_key: str) -> None:
    if plans().get(threat_key):
        plans()[threat_key].pop()


def reset(threat_key: str) -> None:
    plans()[threat_key] = []


# --- Custom scenario controls --------------------------------------------------------------------
def _driver_key(node: str, driver: str) -> str:
    return f"cus_{node}_{driver}"


def clear_custom() -> None:
    for k in [k for k in st.session_state if str(k).startswith("cus_")]:
        del st.session_state[k]


def load_preset() -> None:
    """Copy a preselected threat into the custom controls, as a starting point."""
    clear_custom()
    threat = sim.THREAT_BY_KEY[st.session_state["sim_load_from"]]
    for sup, driver, state in threat.overrides:
        st.session_state[_driver_key(sup, driver)] = state
    for node, start, weeks in threat.outages:
        st.session_state[f"cus_{node}_out"] = True
        st.session_state[f"cus_{node}_weeks"] = (start + 1, start + weeks)


def custom_is_set(node: str) -> bool:
    ss = st.session_state
    drivers = any(ss.get(_driver_key(node, d), FORECAST) != FORECAST for d in CUSTOM_DRIVERS)
    return drivers or ss.get(f"cus_{node}_out", False)


def custom_controls() -> sim.Threat:
    """One tab per network step; returns the threat the controls describe."""
    with ui.surface("muted"):
        st.markdown(
            ":material/info: **Set the threat, not the response.** Choose what goes wrong at each step of the "
            "network. Mitigation strategies (dual sourcing, extra safety stock, supplier visibility) are not "
            "set here: the simulator **recommends** them below for whatever you build, and you decide whether "
            "to apply them."
        )
    load, load_btn, clear_btn = st.columns([3, 1, 1], vertical_alignment="bottom")
    load.selectbox("Start from a preselected threat", list(SHORT), format_func=SHORT.get, key="sim_load_from")
    load_btn.button("Load", icon=":material/download:", on_click=load_preset, width="stretch", key="sim_load")
    clear_btn.button("Clear all", icon=":material/backspace:", on_click=clear_custom, width="stretch",
                     key="sim_clear")

    overrides: dict = {}
    outages = []
    tabs = st.tabs([f"{node} ●" if custom_is_set(node) else node for node in CUSTOM_NODES])
    for tab, node in zip(tabs, CUSTOM_NODES):
        with tab:
            role = next(n for n in net.NODES if n[0] == node)
            st.caption(f"{node_label(node)} · {role[1]}")
            if node in net.SUPPLIERS:
                st.markdown(
                    f"**Risk drivers.** Hold any driver you know at a state for the whole year; drivers left "
                    f"on *{FORECAST}* follow the Markov chain fitted to this supplier's own history."
                )
                if node == "SUP_INT_B":
                    st.caption("The EU backup only ships once dual sourcing is applied, so its drivers matter only then.")
                with st.grid(2, gap="medium"):
                    for d in CUSTOM_DRIVERS:
                        st.session_state.setdefault(_driver_key(node, d), FORECAST)
                        choice = st.segmented_control(
                            net.BN_LABELS[d], [FORECAST, *net.BN_STATES[d]], required=True, key=_driver_key(node, d),
                        )
                        if choice != FORECAST:
                            overrides.setdefault(node, {})[d] = choice
            else:
                st.markdown(
                    "**Site outage.** Manufacturing sites have no risk drivers in the Bayesian network (it models "
                    "supplier risk), but you can take a site down to see how far its inventory carries the network."
                )
            on, weeks = st.columns([1, 3], vertical_alignment="center")
            down = on.toggle("Force an outage", key=f"cus_{node}_out")
            st.session_state.setdefault(f"cus_{node}_weeks", (7, 14))
            first, last = weeks.slider("Weeks down", 1, H, key=f"cus_{node}_weeks", disabled=not down)
            if down:
                outages.append((node, first - 1, last - first + 1))
    st.caption("Distribution centers draw on one shared finished-goods pool in the model, so they are affected "
               "only through the steps upstream.")
    return sim.custom_threat(overrides, outages)


# --- Page ------------------------------------------------------------------------------------------
# Keep the custom controls' values while they are hidden (Streamlit drops the state of widgets that are
# not drawn in a run, e.g. while "Preselected" is chosen).
for _k in [k for k in st.session_state if str(k).startswith("cus_")]:
    st.session_state[_k] = st.session_state[_k]

ui.page_header(
    "Scenario simulator",
    "Choose a threat to the network for the next 52 weeks, or build your own. The **Bayesian network** turns it "
    "into weekly disruption probabilities for every supplier, the **Monte Carlo simulation** plays the year "
    f"forward {SIM_RUNS:,} times, and the map shows how the trouble travels downstream, week by week. The "
    "simulator then **recommends the mitigation** that lowers the expected cost of the year the most; apply it "
    "to see the network and the numbers change, and keep going until nothing more pays off.",
)

# --- 1. Scenario -------------------------------------------------------------------------------
with ui.section("Scenario", "Choose a threat", icon=":material/warning:"):
    mode = st.segmented_control(
        "Scenario type", ["Preselected", "Custom"], default="Preselected", required=True, key="sim_mode",
        format_func=lambda m: {"Preselected": ":material/list: Preselected", "Custom": ":material/tune: Custom"}[m],
        label_visibility="collapsed",
    )
    if mode == "Preselected":
        threat_key = st.segmented_control(
            "Threat", list(SHORT), default="shanghai_lockdown", required=True,
            format_func=lambda k: f"{sim.THREAT_BY_KEY[k].icon} {SHORT[k]}", key="sim_threat",
            label_visibility="collapsed",
        )
        threat = sim.THREAT_BY_KEY[threat_key]
    else:
        threat = custom_controls()

    st.markdown(f"**{threat.name}.** {threat.description}")
    for node, start, weeks in threat.outages:
        st.caption(
            f":material/event: {node} forced down in weeks {start + 1}–{start + weeks} "
            f"({week_date(start):%d %b} to {week_date(start + weeks - 1):%d %b %Y})."
        )
    with st.expander("Bayesian network: P(at least one disruption starts in the 52 weeks)", icon=":material/hub:"):
        # The Bayesian network's side of the hand-off: chance of a disruption starting at each supplier.
        base_bn = handoff()[2].set_index("supplier_id")["p_disruption_year"]
        threat_bn = handoff(threat.override_dict())[2].set_index("supplier_id")["p_disruption_year"]
        bn_table = pd.DataFrame(
            {
                "Supplier": [SUPPLIER_NAMES[s] for s in net.SUPPLIERS],
                "Expected year": [f"{base_bn[s]:.0%}" for s in net.SUPPLIERS],
                "This threat": [f"{threat_bn[s]:.0%}" for s in net.SUPPLIERS],
            }
        )
        st.table(bn_table.set_index("Supplier"))
        if not threat.overrides and threat.outages:
            st.caption("This threat does not change the risk drivers; the outages are forced on top of them.")

applied = list(plans().get(threat.key, []))
result, summary, rec = evaluate_plan(threat, applied)
base_result, base_summary = simulate_plan(threat, [])

if msg := st.session_state.pop("sim_applied_msg", None):
    st.toast(f"Applied: {msg}. The map and numbers now include it.", icon=":material/check_circle:")

# --- 2. Downstream effects: the map over time ---------------------------------------------------
trouble = sim.node_trouble(result)
base_trouble = sim.node_trouble(base_result)
worst = sim.worst_week(result)
backup_active = "Dual-source intermediate" in applied
NOTE = {
    **{s: "Down this week" for s in net.SUPPLIERS},
    **{s: "Down, or an input buffer under 1 week of demand" for s in net.SITES},
    **{d: "Cannot serve all demand this week" for d in net.DCS},
}

st.session_state.setdefault("sim_week", worst + 1)
st.session_state.setdefault("sim_playing", False)


def jump_to_worst() -> None:
    st.session_state["sim_playing"] = False
    st.session_state["sim_week"] = worst + 1


def toggle_play() -> None:
    playing = not st.session_state["sim_playing"]
    if playing and st.session_state["sim_week"] >= H:
        st.session_state["sim_week"] = 1  # play again from the start
    st.session_state["sim_playing"] = playing


def on_slider() -> None:
    """The user moved the week slider. While playing it is disabled, and every timed rerun also sends the
    browser's last-known slider value, which lags the animation; ignoring it then keeps a stale value
    from rewinding playback."""
    if not st.session_state["sim_playing"]:
        st.session_state["sim_week"] = st.session_state["sim_week_slider"]


playing_now = st.session_state["sim_playing"]


@st.fragment(run_every=FRAME_SECONDS if playing_now else None)
def network_over_time() -> None:
    # Animation: while playing, every timed rerun of this fragment advances the slider one week. The
    # timer is set when the page runs, so starting or stopping it needs one full rerun.
    if st.session_state["sim_playing"] != playing_now:
        st.rerun()
    if st.session_state["sim_playing"]:
        if st.session_state["sim_week"] >= H:
            st.session_state["sim_playing"] = False
            st.rerun()
        st.session_state["sim_week"] += 1

    with ui.card(name="sim-map"):
        st.caption(":material/map: Downstream effects")
        st.subheader("The network, week by week", anchor=False)
        play, ctl, btn = st.columns([1.1, 5, 1.4], vertical_alignment="bottom")
        with play:
            st.button("Pause" if playing_now else "Play", icon=":material/pause:" if playing_now else ":material/play_arrow:",
                      type="primary", on_click=toggle_play, width="stretch", key="sim_play",
                      help="Animate the year: the map and chart step through all 52 weeks.")
        with ctl:
            week = st.session_state["sim_week"]
            st.session_state["sim_week_slider"] = week
            st.slider("Week of the forecast year", 1, H, key="sim_week_slider", on_change=on_slider,
                      disabled=playing_now, help="Drag to move through the year; the map and the chart follow.")
        with btn:
            st.button("Worst week", icon=":material/skip_next:", on_click=jump_to_worst, width="stretch",
                      key="sim_worst", help=f"Week {worst + 1}, when a stockout is most likely under the current plan.")
        w = week - 1
        row, base_row = trouble.iloc[w], base_trouble.iloc[w]
        notes = {
            n: f"{NOTE[n]}: {row[n]:.0%} of runs" + (f" (no mitigation: {base_row[n]:.0%})" if applied else "")
            for n in trouble.columns
        }
        map_col, side = st.columns([3, 1], gap="medium")
        with map_col:
            network_view.trouble_map("sim_map", row.to_dict(), notes, backup_active, height=440)
        with side:
            st.markdown(f"**Week {week}** · {week_date(w):%d %b %Y}")
            st.metric("P(stockout this week)", f"{result['p_stockout_week'][w]:.0%}",
                      delta=f"{(result['p_stockout_week'][w] - base_result['p_stockout_week'][w]) * 100:+.0f} pts"
                      if applied else None, delta_color="inverse",
                      help="Share of runs in which the distribution centers cannot serve all demand this week.")
            hot = row.sort_values(ascending=False)
            hot = hot[hot >= 0.05].head(4)
            if len(hot):
                st.caption("Most affected this week")
                st.markdown("\n".join(f"- **{n}** {v:.0%}" for n, v in hot.items()))
            else:
                st.caption("No node is in trouble in more than 5% of runs this week.")
        st.caption(
            "Halo and lane color show the share of simulated years in which a node is in trouble that week: "
            "gray, rarely; amber, about a quarter of runs; red, most runs. Suppliers: down. Sites: down, or an "
            "input buffer below one week of demand. Distribution centers: demand not fully served. "
            + ("The EU backup is now in use (solid lane). " if backup_active else "")
            + "Hover a node for its numbers."
        )

        # Weekly P(stockout): no mitigation vs. the current plan, with the selected week marked.
        lines = pd.DataFrame(
            {
                "week": list(range(1, H + 1)) * (2 if applied else 1),
                "p": list(base_result["p_stockout_week"]) + (list(result["p_stockout_week"]) if applied else []),
                "plan": ["No mitigation"] * H + (["Current plan"] * H if applied else []),
            }
        )
        domain = list(PLAN_COLORS) if applied else ["No mitigation"]
        chart = alt.Chart(lines).mark_line(strokeWidth=2).encode(
            x=alt.X("week:Q", title="Week of the forecast year", scale=alt.Scale(domain=[1, H], nice=False)),
            y=alt.Y("p:Q", title="P(stockout that week)", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("plan:N", title=None, scale=alt.Scale(domain=domain, range=[PLAN_COLORS[d] for d in domain]),
                            legend=alt.Legend(orient="top")),
            tooltip=[alt.Tooltip("plan:N", title="Plan"), alt.Tooltip("week:Q", title="Week"),
                     alt.Tooltip("p:Q", title="P(stockout)", format=".0%")],
        )
        rule = alt.Chart(pd.DataFrame({"week": [week]})).mark_rule(color="#8A938E", strokeDash=[4, 3]).encode(x="week:Q")
        st.altair_chart((chart + rule).properties(height=200).configure(background="transparent"), width="stretch")


network_over_time()

# --- 3. Decision: impact of the current plan and the recommended next step ----------------------
kpis = [
    ("Fill rate", "fill_rate_mean", lambda v: f"{v:.1%}", lambda d: f"{d * 100:+.1f} pts", "normal",
     "Share of patient demand served from stock in the week it arises.", ":material/inventory_2:"),
    ("P(any stockout)", "p_any_stockout", lambda v: f"{v:.0%}", lambda d: f"{d * 100:+.0f} pts", "inverse",
     "Share of runs with at least one week of unmet demand.", ":material/remove_shopping_cart:"),
    ("Patient-weeks lost", "patient_weeks_lost_mean", lambda v: f"{v:,.0f}", lambda d: f"{d:+,.0f}", "inverse",
     "Expected weeks of therapy patients go without (demand that was lost, not backordered).", ":material/personal_injury:"),
    ("Expected lost sales", "revenue_at_risk_mean", money, lambda d: f"{d / 1e6:+,.1f}M", "inverse",
     "Average revenue lost to shortages over the year.", ":material/payments:"),
    ("CVaR 95% lost sales", "revenue_at_risk_cvar95", money, lambda d: f"{d / 1e6:+,.1f}M", "inverse",
     "Average lost sales in the worst 5% of runs (conditional value at risk).", ":material/trending_down:"),
    ("Expected cost", "expected_cost", money, lambda d: f"{d / 1e6:+,.1f}M", "inverse",
     f"Expected lost sales plus {sim.HOLDING_COST_RATE:.0%} a year carrying cost of the inventory held: the "
     "number the recommendation minimizes.", ":material/account_balance:"),
]
cur = {**summary, "expected_cost": sim.expected_cost(summary)}
ref = {**base_summary, "expected_cost": sim.expected_cost(base_summary)}

with ui.section("Decision", "Impact and recommended mitigation", icon=":material/recommend:"):
    st.caption(
        f"Current plan: {' + '.join(applied) if applied else 'no mitigation'}. {SIM_RUNS:,} simulated years per "
        "plan; every plan uses the same random draws (common random numbers), so differences between plans come "
        "from the mitigation, not from noise."
    )
    with st.grid(3, gap="small"):
        for label, key, fmt, dfmt, color, help_, icon in kpis:
            with ui.surface("muted", height="stretch"):
                st.metric(label, fmt(cur[key]), delta=dfmt(cur[key] - ref[key]) if applied else None,
                          delta_color=color, help=help_ + (" Change is vs. no mitigation." if applied else ""),
                          icon=icon)
    st.space("small")
    rec_col, plan_col = st.columns([3, 2], gap="large")
    with rec_col:
        if rec.name:
            m = sim.MITIGATIONS[rec.name]
            row = rec.options.iloc[0]
            with ui.surface("good"):
                st.markdown(f"Recommended: {m.icon} **{rec.name}**")
                st.markdown(m.description)
                st.markdown(
                    f"Lowers the expected cost of the year by **{money(row['saving'])}** "
                    f"(lost sales {row['lost_revenue_change'] / 1e6:+,.1f}M, carrying cost "
                    f"{row['carrying_cost_change'] / 1e6:+,.1f}M). P(any stockout) "
                    f"{summary['p_any_stockout']:.0%} → {row['p_any_stockout']:.0%}, fill rate "
                    f"{summary['fill_rate_mean']:.1%} → {row['fill_rate']:.1%}."
                )
                st.button("Apply?", type="primary", icon=":material/check:", on_click=apply_mitigation,
                          args=(threat.key, rec.name), key="sim_apply")
        else:
            with ui.surface("muted"):
                if len(rec.options):
                    top = rec.options.iloc[0]
                    effect = (
                        f"would save only ${top['saving'] / 1e6:,.2f}M" if top["saving"] > 0
                        else f"would raise it by ${-top['saving'] / 1e6:,.2f}M"
                    )
                    st.markdown(
                        ":material/check_circle: **No further mitigation recommended.** The expected cost of "
                        f"the current plan is {money(rec.current_cost)}; the best remaining option, "
                        f"*{top['mitigation']}*, {effect}, below the bar of {money(sim.MIN_GAIN_USD)} and "
                        f"{sim.MIN_GAIN_SHARE:.0%} of the current cost."
                    )
                else:
                    st.markdown(":material/check_circle: **Every mitigation is applied.**")
    with plan_col:
        st.markdown("**Current plan**")
        if applied:
            st.markdown("\n".join(f"{i}. {sim.MITIGATIONS[a].icon} {a}" for i, a in enumerate(applied, 1)))
        else:
            st.caption("No mitigation applied: today's network.")
        b1, b2 = st.columns(2)
        b1.button("Undo last", icon=":material/undo:", on_click=undo, args=(threat.key,), disabled=not applied,
                  key="sim_undo", width="stretch")
        b2.button("Reset", icon=":material/restart_alt:", on_click=reset, args=(threat.key,), disabled=not applied,
                  key="sim_reset", width="stretch")

    if len(rec.options):
        with st.expander("Compare every remaining option", icon=":material/table:"):
            opts = rec.options
            st.table(
                pd.DataFrame(
                    {
                        "Mitigation": opts["mitigation"],
                        "Expected cost saved": opts["saving"].map(money),
                        "Lost sales change": opts["lost_revenue_change"].map(lambda d: f"{d / 1e6:+,.1f}M"),
                        "Carrying cost change": opts["carrying_cost_change"].map(lambda d: f"{d / 1e6:+,.2f}M"),
                        "Fill rate": opts["fill_rate"].map(lambda v: f"{v:.1%}"),
                        "P(any stockout)": opts["p_any_stockout"].map(lambda v: f"{v:.0%}"),
                        "CVaR 95%": opts["cvar95"].map(money),
                    }
                ).set_index("Mitigation")
            )
            st.caption("You can also apply an option that is not recommended:")
            cols = st.columns(len(opts))
            for col, name in zip(cols, opts["mitigation"]):
                col.button(name, icon=sim.MITIGATIONS[name].icon, on_click=apply_mitigation, args=(threat.key, name),
                           key=f"sim_apply_{name}", width="stretch")

# --- Takeaway ---------------------------------------------------------------------------------
path = recommended_path(threat)
end_summary = simulate_plan(threat, path)[1]
if path:
    steps = " → ".join(f"**{p}**" for p in path)
    ui.takeaway(
        f"Under *{threat.name}*, with no mitigation P(any stockout) is {base_summary['p_any_stockout']:.0%} and "
        f"expected lost sales are {money(base_summary['revenue_at_risk_mean'])}. The recommended sequence is "
        f"{steps}: it brings P(any stockout) to {end_summary['p_any_stockout']:.0%}, expected lost sales to "
        f"{money(end_summary['revenue_at_risk_mean'])} and expected cost (lost sales plus carrying cost) from "
        f"{money(sim.expected_cost(base_summary))} to {money(sim.expected_cost(end_summary))}. After that, no "
        "remaining mitigation pays for itself."
    )
else:
    ui.takeaway(
        f"Under *{threat.name}*, no mitigation clears the bar: P(any stockout) is "
        f"{base_summary['p_any_stockout']:.0%} and expected lost sales {money(base_summary['revenue_at_risk_mean'])}, "
        "and none of the options lowers the expected cost by enough to pay for itself."
    )

with st.expander("How the recommendation works, and its assumptions", icon=":material/info:"):
    st.markdown(
        f"""
- **Expected cost** of a plan = expected revenue lost to shortages + {sim.HOLDING_COST_RATE:.0%} a year of the
  average inventory value (capital, storage and expiry). More safety stock lowers lost sales but raises this
  carrying cost, so it is not free.
- The recommendation is the remaining mitigation that lowers the expected cost the most when added to the
  current plan (a greedy search). It is shown only if it saves at least {money(sim.MIN_GAIN_USD)} and
  {sim.MIN_GAIN_SHARE:.0%} of the current expected cost; below that, the difference is within what a modest
  change in assumptions could undo.
- Not priced: a premium for the EU backup's material, the one-off cost of qualifying it, and the cost of the
  visibility program. Treat a recommendation as "worth costing", not as a final business case.
- Disruption probabilities come from the Bayesian network hand-off; disruption lengths (lognormal by cause),
  lead times and demand come from history. The backup starts after {mc.BACKUP_START_WK} weeks and ramps up over
  {mc.BACKUP_RAMP_WK}; half of unmet demand is backordered and half is lost. A forced site outage stops that
  site's production; its inputs and outputs already in stock still move.
"""
    )
    st.page_link("pages/7_Monte_Carlo.py", label="Monte Carlo design and validation", icon=":material/casino:")

ui.up_next(PAGE)
ui.data_sources_footer()
