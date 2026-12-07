import datetime as dt

import altair as alt
import pandas as pd
import streamlit as st

import ui
from app_data import load_tables
from network_view import show_network
from risk import network as net

tables = load_tables()
sw = tables["supplier_weekly"]
events = tables["disruption_events"].assign(
    start=lambda d: pd.to_datetime(d["start_date"]),
    cause=lambda d: d["cause"].str.replace("_", " "),
)
demand = tables["demand_weekly"]
start_date = pd.Timestamp(net.START_DATE).date()


def date_of(week: int) -> dt.date:
    return start_date + dt.timedelta(weeks=int(week))


ui.page_header(
    "Data analysis",
    f"Before forecasting the next year, look at the last five. I generated **five years of synthetic "
    f"supply chain data** for {net.PRODUCT}: weekly supplier risk monitoring, disruption events, shipments "
    "and demand, plus the network they flow through. Three risk drivers, geopolitical risk, natural hazards "
    "and regulatory risk, are real public data for each supplier's city or country.",
)

# Facts for the takeaways, computed so they stay true if the data is regenerated.
weeks_down = events.groupby("node_id")["duration_wk"].sum()
top_sup = weeks_down.idxmax()
top_events = events[events["node_id"] == top_sup]
# Weeks lost by cause for that supplier, largest first, e.g. "financial (46 weeks) and geopolitical (44)".
top_weeks = top_events.groupby("cause")["duration_wk"].sum().sort_values(ascending=False)
top_causes = (
    f"{top_weeks.index[0]} causes ({top_weeks.iloc[0]} weeks)"
    if top_weeks.iloc[0] > top_weeks.sum() / 2
    else f"{top_weeks.index[0]} ({top_weeks.iloc[0]} weeks) and {top_weeks.index[1]} ({top_weeks.iloc[1]}) causes"
)
yearly_demand = demand.groupby("week")["demand_units"].sum()
demand_growth = yearly_demand.tail(52).mean() / yearly_demand.head(52).mean() - 1

# --- Summary ------------------------------------------------------------------
st.subheader("Five years in four numbers", anchor=False)
supplier_ships = tables["shipments"][tables["shipments"]["from_node"].str.startswith("SUP")]
ui.kpi_row(
    [
        ("Supplier-weeks tracked", f"{len(sw):,}",
         f"{sw['supplier_id'].nunique()} suppliers × {net.N_WEEKS} weeks of risk monitoring, one row each "
         "in supplier_weekly.csv.", ":material/calendar_month:"),
        ("Disruption episodes", f"{len(events)}",
         "Times a supplier stopped shipping, 2021–2025. A new trigger during an ongoing disruption is "
         "counted as part of the same episode.", ":material/bolt:"),
        ("Median disruption", f"{events['duration_wk'].median():.0f} weeks",
         "Half of all episodes lasted this long or less. Lengths vary by cause; financial and geopolitical "
         "ones run longest.",
         ":material/timer:"),
        ("Supplier on-time-in-full", f"{supplier_ships['on_time_in_full'].mean():.1%}",
         "Share of supplier shipments that arrived on time, in full and passed quality inspection.",
         ":material/local_shipping:"),
    ]
)
ui.takeaway(
    f"Disruptions are not rare: across five suppliers there were {len(events)} of them in five years, about "
    f"one every {net.N_WEEKS / len(events):.0f} weeks. Most are short, but a few last for months, and those are the ones that "
    "can empty the downstream inventory."
)

# --- Supply network over time -------------------------------------------------
st.subheader("Where and when the network broke", anchor=False)
st.caption(
    "The timeline under the map shows every disruption as a bar, one row per supplier, so you can see how "
    "long each lasted and where they overlapped. Press Play to watch the five years go by, drag the slider "
    "or click anywhere on the timeline to move through them, and click a bar to see the network when that "
    "disruption started."
)

# Gantt rows, top to bottom: the two single-source suppliers, the backup, then the others.
GANTT_ROWS = ["SUP_INT", "SUP_API_A", "SUP_INT_B", "SUP_EXC", "SUP_PKG"]
ROW_OF = {sup: i for i, sup in enumerate(GANTT_ROWS)}
# Every timeline layer sits on one continuous row scale so the chart can stretch to its height.
# Row i spans i - 0.5 .. i + 0.5; bars fill the middle of their row.
ROWS = alt.Scale(domain=[len(GANTT_ROWS) - 0.5, -0.5])
ROW_AXIS = alt.Axis(
    title=None,
    values=list(range(len(GANTT_ROWS))),
    labelExpr=f"{GANTT_ROWS}[datum.value]",
    grid=False,
    ticks=False,
    domain=False,
    labelPadding=6,
)

WEEKS = pd.DataFrame({"week": range(net.N_WEEKS)}).assign(
    start=lambda d: pd.to_datetime(net.START_DATE) + pd.to_timedelta(d["week"] * 7, unit="D"),
    end=lambda d: d["start"] + pd.Timedelta(days=7),
    lo=-0.5,
    hi=len(GANTT_ROWS) - 0.5,
)
EPISODES = events.assign(
    end=lambda d: d["start"] + pd.to_timedelta(d["duration_wk"] * 7, unit="D"),
    row=lambda d: d["node_id"].map(ROW_OF),
    lo=lambda d: d["row"] - 0.32,
    hi=lambda d: d["row"] + 0.32,
)
EVENT_WEEKS = sorted(events["start_week"].unique())

FRAME_SECONDS = 0.45  # animation speed while playing
WEEKS_PER_FRAME = 2  # about a minute for the five years
# The x axis is pinned to the five years, so the chart starts at the first week.
TIME = alt.Scale(domain=[WEEKS["start"].iloc[0].isoformat(), WEEKS["end"].iloc[-1].isoformat()], nice=False)

# The timeline, Gantt style: one near-invisible bar per week across the whole chart (press or drag
# anywhere to scrub), under one bar per disruption in its supplier's row (click one to jump to its start).
# Disruptions running in the chosen week are solid; the rest are faded. The spec is built once per page
# run; each animation frame only sets the `week` parameter, because rebuilding and validating the Altair
# chart took longer than a frame.
week_param = alt.param(name="week", value=0)
scrub = alt.selection_point(name="scrub", fields=["week"], on="pointerdown, pointermove[event.buttons > 0]", clear=False)
pick = alt.selection_point(name="pick", fields=["start_week"], on="click", clear=False)
weeks_layer = (
    alt.Chart(WEEKS)
    .mark_rect(opacity=0.001, cursor="ew-resize")
    .encode(
        x=alt.X("start:T", title=None, scale=TIME, axis=alt.Axis(format="%Y", tickCount="year", grid=True)),
        x2="end:T",
        y=alt.Y("lo:Q", axis=ROW_AXIS, scale=ROWS),
        y2="hi:Q",
        tooltip=alt.value(None),
    )
    .add_params(scrub)
)
row_lines = (
    alt.Chart(pd.DataFrame({"row": range(len(GANTT_ROWS))}))
    .mark_rule(color="#e5e7eb", strokeWidth=1)
    .encode(y=alt.Y("row:Q", axis=ROW_AXIS, scale=ROWS))
)
bars = (
    alt.Chart(EPISODES)
    .mark_rect(cornerRadius=2, cursor="pointer", stroke="white", strokeWidth=0.5)
    .encode(
        x=alt.X("start:T", scale=TIME),
        x2="end:T",
        y=alt.Y("lo:Q", axis=ROW_AXIS, scale=ROWS),
        y2="hi:Q",
        color=alt.Color("cause:N", scale=alt.Scale(domain=ui.CAUSES, range=ui.CAUSE_COLORS),
                        legend=alt.Legend(orient="top", direction="horizontal", title=None)),
        opacity=alt.condition("datum.start_week <= week && week < datum.start_week + datum.duration_wk",
                              alt.value(1.0), alt.value(0.45)),
        tooltip=[
            alt.Tooltip("node_id:N", title="Supplier"),
            alt.Tooltip("start:T", title="Started"),
            alt.Tooltip("end:T", title="Ended"),
            alt.Tooltip("duration_wk:Q", title="Weeks"),
            alt.Tooltip("cause:N", title="Cause"),
        ],
    )
    .add_params(pick)
)
marker = (
    alt.Chart(WEEKS)
    .transform_filter("datum.week == week")
    .mark_rule(color="#0f172a", strokeWidth=2)
    .encode(x=alt.X("start:T", scale=TIME), y=alt.Y("lo:Q", axis=ROW_AXIS, scale=ROWS), y2="hi:Q")
)
TIMELINE_SPEC = (
    (weeks_layer + row_lines + bars + marker).add_params(week_param).configure(background="transparent").to_dict()
)


def timeline_spec(week: int) -> dict:
    """The timeline spec with the chosen week set (a shallow copy; the shared spec is not changed)."""
    params = [{**p, "value": week} if p["name"] == "week" else p for p in TIMELINE_SPEC["params"]]
    return {**TIMELINE_SPEC, "params": params}


if not isinstance(st.session_state.get("net_week"), int):
    st.session_state["net_week"] = 0
st.session_state.setdefault("net_playing", False)


def on_timeline() -> None:
    """Move to the week the user scrubbed to or the disruption they clicked. Both selections are
    kept by the chart, so act only on the one that changed. A click on a bar can also nudge the
    scrub selection, so the bar is checked last and wins."""
    st.session_state["net_playing"] = False
    selection = st.session_state["event_timeline"].selection
    seen = st.session_state.setdefault("timeline_seen", {})
    for name, field in (("scrub", "week"), ("pick", "start_week")):
        values = [v for v in selection.get(name) or [] if field in v]
        if values and values != seen.get(name):
            st.session_state["net_week"] = int(values[0][field])
        seen[name] = values


def step(direction: int) -> None:
    st.session_state["net_playing"] = False
    week = st.session_state["net_week"]
    candidates = [w for w in EVENT_WEEKS if (w < week if direction < 0 else w > week)]
    if candidates:
        st.session_state["net_week"] = int(candidates[-1] if direction < 0 else candidates[0])


def toggle_play() -> None:
    playing = not st.session_state["net_playing"]
    if playing and st.session_state["net_week"] >= net.N_WEEKS - 1:
        st.session_state["net_week"] = 0  # play again from the start
    st.session_state["net_playing"] = playing


def on_slider() -> None:
    """The user moved the slider. While playing it is disabled, and every timed rerun also sends the
    browser's last-known slider value, which lags the animation; ignoring it then keeps a stale value
    from rewinding or stopping playback."""
    if not st.session_state["net_playing"]:
        st.session_state["net_week"] = st.session_state["net_week_slider"]


playing_now = st.session_state["net_playing"]


@st.fragment(run_every=FRAME_SECONDS if playing_now else None)
def network_over_time() -> None:
    # Animation: while playing, every timed rerun of this fragment advances the week. The timer is set
    # when the page runs, so starting or stopping it needs one full rerun.
    if st.session_state["net_playing"] != playing_now:
        st.rerun()
    if st.session_state["net_playing"]:
        if st.session_state["net_week"] >= net.N_WEEKS - 1:
            st.session_state["net_playing"] = False
            st.rerun()
        st.session_state["net_week"] = min(st.session_state["net_week"] + WEEKS_PER_FRAME, net.N_WEEKS - 1)
    week = st.session_state["net_week"]
    active = events[(events["start_week"] <= week) & (week < events["start_week"] + events["duration_wk"])]
    disrupted = {
        r.node_id: f"{r.cause}, week {week - r.start_week + 1} of {r.duration_wk}" for r in active.itertuples()
    }
    with ui.card(name="network-over-time"):
        show_network("data_network_view", disrupted=disrupted, default="Map")

        play, slider = st.columns([1, 6], vertical_alignment="bottom")
        with play:
            st.button("Pause" if playing_now else "Play",
                      icon=":material/pause:" if playing_now else ":material/play_arrow:", type="primary",
                      on_click=toggle_play, width="stretch", key="net_play",
                      help="Animate the five years: the map and the timeline step through them.")
        with slider:
            st.session_state["net_week_slider"] = week
            st.select_slider("Week", options=range(net.N_WEEKS), key="net_week_slider", on_change=on_slider,
                             disabled=playing_now, format_func=lambda w: f"{date_of(w):%b %d, %Y}",
                             label_visibility="collapsed")

        st.vega_lite_chart(
            timeline_spec(week),
            height=230,
            on_select=on_timeline,
            key="event_timeline",
            alt="Gantt chart of disruption episodes from 2021 to 2025, one row per supplier, colored by cause, "
            "with the chosen week marked; drag along it or click a disruption to update the map",
        )

        status, buttons = st.columns([3, 2], vertical_alignment="center")
        with status:
            when = f"**Week of {date_of(week):%b %d, %Y}:**"
            if disrupted:
                st.markdown(f"{when} " + "; ".join(f"{node} down ({note})" for node, note in disrupted.items()))
            else:
                st.markdown(f"{when} no supplier disrupted.")
        with buttons, st.container(horizontal=True, horizontal_alignment="right", gap="small"):
            st.button("Previous", icon=":material/chevron_left:", on_click=step, args=(-1,), help="Previous disruption",
                      disabled=week <= EVENT_WEEKS[0])
            st.button("Next", icon=":material/chevron_right:", icon_position="right", on_click=step, help="Next disruption",
                      args=(1,), disabled=week >= EVENT_WEEKS[-1])


network_over_time()

ui.takeaway(
    f"**{top_sup}** had {len(top_events)} of the {len(events)} episodes but "
    f"{weeks_down[top_sup] / weeks_down.sum():.0%} of all supplier-weeks lost, driven by "
    f"{top_causes}. It is a single source, so it is the supplier to model first."
)

# --- Five years at a glance ---------------------------------------------------
st.subheader("Demand and disruptions over five years", anchor=False)
left, right = st.columns(2, gap="medium")
with left, ui.card(height="stretch"):
    st.markdown(
        "**Total weekly demand**",
        help="Packs demanded across all three distribution centers. Demand grows about 3% a year with a "
        "yearly cycle and occasional spikes.",
    )
    weekly = demand.groupby("week_start", as_index=False)["demand_units"].sum()
    weekly["week_start"] = pd.to_datetime(weekly["week_start"])
    line = (
        alt.Chart(weekly)
        .mark_line(strokeWidth=1.5, color="#1F5C55")
        .encode(
            x=alt.X("week_start:T", title=None),
            y=alt.Y("demand_units:Q", title="Packs per week", scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip("week_start:T", title="Week"), alt.Tooltip("demand_units:Q", title="Packs", format=",")],
        )
    )
    st.altair_chart(line.configure(background="transparent"), alt="Total weekly demand rises about 3% a year with a yearly cycle and a few spikes")
with right, ui.card(height="stretch"):
    st.markdown(
        "**Disruption episodes by supplier and cause**",
        help="Number of disruption episodes per supplier, 2021–2025, split by what triggered them.",
    )
    counts = events.groupby(["node_id", "cause"], as_index=False).size()
    counts["cause_order"] = counts["cause"].map(ui.CAUSES.index)  # stack in ui.CAUSES order
    chart = (
        alt.Chart(counts)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            y=alt.Y("node_id:N", title=None, sort="-x"),
            x=alt.X("sum(size):Q", title="Episodes, 2021–2025"),
            color=alt.Color("cause:N", title="Cause", scale=alt.Scale(domain=ui.CAUSES, range=ui.CAUSE_COLORS),
                            legend=alt.Legend(orient="bottom", columns=2)),
            order=alt.Order("cause_order:Q"),
            tooltip=["node_id:N", "cause:N", alt.Tooltip("size:Q", title="Episodes")],
        )
    )
    st.altair_chart(chart.configure(background="transparent"), alt="SUP_INT in China has the most disruption episodes")

ui.takeaway(
    f"Demand grew about {demand_growth:.0%} from the first year to the last, so the network has less slack "
    "every year, while disruptions keep recurring at the same suppliers. The models need to quantify how "
    "much of next year's supply is at risk, and which mitigation reduces that risk most."
)

ui.up_next("pages/4_Data.py")
ui.data_sources_footer()
