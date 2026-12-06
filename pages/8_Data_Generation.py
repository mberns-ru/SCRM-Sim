import json

import numpy as np
import pandas as pd
import streamlit as st

import ui
from app_data import load_ground_truth, load_tables
from risk import external as ext
from risk import markov as mk
from risk import network as net
from risk.data import TABLE_DOCS as TABLES
from risk.data import TABLE_SUMMARIES as SUMMARIES

tables = load_tables()
truth = load_ground_truth()
sw = tables["supplier_weekly"].sort_values(["supplier_id", "week"])
events = tables["disruption_events"]
sources = json.loads(ext.SOURCES_FILE.read_text(encoding="utf-8"))
synthetic = truth["synthetic_drivers"]
triggers = truth["noisy_or_triggers"]

# State colors in the chain diagrams: calm, elevated, severe.
STATE_FILL = {0: "#E3F2E8", 1: "#FBEBC8", 2: "#F6D5C8"}
EDGE = "#64748b"


def chain_dot(states: list[str], P: np.ndarray, counts: np.ndarray | None = None) -> str:
    """Graphviz source for a Markov chain: one circle per state, one arrow per possible transition,
    labelled with its weekly probability (and the number of times it was seen, if `counts`)."""
    severe = len(states) - 1
    lines = [
        "digraph G {",
        '  rankdir=LR; bgcolor="transparent"; nodesep=0.5; ranksep=0.9;',
        '  node [shape=circle, style=filled, fixedsize=true, width=0.85, fontname="Helvetica", fontsize=15, '
        f'color="{EDGE}", fontcolor="#1D2622"];',
        f'  edge [fontname="Helvetica", fontsize=14, color="{EDGE}", fontcolor="#334155", arrowsize=0.6];',
    ]
    for i, s in enumerate(states):
        fill = STATE_FILL[0 if i == 0 else (2 if i == severe else 1)]
        seen = not np.isnan(P[i]).any()
        style = "" if seen else ', style="filled,dashed", label=<' + s + '<BR/><FONT POINT-SIZE="9">not seen</FONT>>'
        lines.append(f'  "{s}" [fillcolor="{fill}"{style}];')
    # Invisible links keep the states in one row in order, so a chain with unseen (unlinked) states is laid
    # out, and scaled, like a full one instead of as a tall stack of oversized circles.
    for a, b in zip(states, states[1:]):
        lines.append(f'  "{a}" -> "{b}" [style=invis];')
    for i, a in enumerate(states):
        for j, b in enumerate(states):
            p = P[i, j]
            if np.isnan(p) or p <= 0:
                continue
            label = f"{p:.3f}" if p < 0.995 else f"{p:.4f}"
            if counts is not None:
                label += f" ({int(counts[i, j])})"
            loop = ', headport="n", tailport="n"' if i == j else ""
            lines.append(f'  "{a}" -> "{b}" [label=" {label} ", penwidth={0.8 + 2.2 * p:.2f}{loop}];')
    lines.append("}")
    return "\n".join(lines)


def weeks_text(x: float) -> str:
    return "no exit seen" if np.isinf(x) else f"{x:.0f} weeks"


def share_text(P: np.ndarray, states: list[str]) -> str:
    pi = mk.stationary(P)
    return ", ".join(f"{s} {p:.0%}" for s, p in zip(states, pi))


# --- Header ----------------------------------------------------------------------------
ui.page_header(
    "How the data was generated",
    f"The history behind every model is part real, part simulated. Three risk drivers are **real public "
    "data** for each supplier's city or country; everything else is sampled by `data/generate_data.py` "
    "from a known **ground-truth model**, so each model's answer can be checked against the parameters "
    "that produced the data. This page walks through that model: where the real data comes from, the "
    "**Markov chains** that move the synthetic drivers week to week, and how the drivers turn into "
    "disruptions, rejected lots, shipments and demand.",
)

n_sup_weeks = len(sw)
ui.kpi_row(
    [
        ("Supplier-weeks", f"{n_sup_weeks:,}", f"{len(net.SUPPLIERS)} suppliers × {net.N_WEEKS} weeks", ":material/calendar_month:"),
        ("Real-data drivers", "3", "Geopolitical risk, natural hazard and regulatory risk", ":material/public:"),
        ("Synthetic drivers", "5", "Financial stress, quality audit, capacity, dual sourcing, visibility", ":material/casino:"),
        ("Disruption episodes", f"{len(events)}", f"Generated with seed {truth['seed']} (numpy default_rng): the "
         "same seed always gives the same files", ":material/bolt:"),
    ]
)

# --- The files behind it -------------------------------------------------------
with ui.section("Dataset", "The files behind it", icon=":material/folder_open:"):
    st.markdown(
        "The generator writes seven CSV files, plus `ground_truth.json` for validation. Every page reads from "
        f"these files; the rest of this page explains how they were made. {net.PRODUCT}, its suppliers and "
        "sites are fictional."
    )
    with st.grid(len(TABLES), gap="small", min_column_width=190):
        for name in TABLES:
            with ui.surface("muted", height="stretch"):
                st.markdown(f"**:material/description: `{name}.csv`**")
                st.caption(SUMMARIES[name])
                st.caption(f"{len(tables[name]):,} rows")
    with st.expander("Columns and preview of each file", icon=":material/table_view:"):
        for tab, (name, (desc, cols)) in zip(st.tabs([f"{n}.csv" for n in TABLES]), TABLES.items()):
            with tab:
                df = tables[name]
                st.markdown(f"{desc} **{len(df):,} rows.**")
                st.table(pd.DataFrame({"Column": list(cols), "Meaning": list(cols.values())}).set_index("Column"))
                st.dataframe(df.head(200), hide_index=True, height=260, alt=f"First rows of {name}.csv")

# --- Pipeline -------------------------------------------------------------------------
PIPELINE = f"""digraph G {{
  rankdir=LR; bgcolor="transparent"; nodesep=0.25; ranksep=0.45;
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12, color="{EDGE}", fillcolor="#FFFFFF",
        fontcolor="#1D2622", margin="0.12,0.06"];
  edge [color="{EDGE}", arrowsize=0.6];
  subgraph cluster_fetch {{ label="1. fetch (network)"; fontname="Helvetica"; fontsize=11; fontcolor="#64748b";
    style="rounded,dashed"; color="#cbd5e1";
    gpr [label="Country GPR index\\nmonthly", fillcolor="#dbeafe"];
    gdacs [label="GDACS alerts\\nevents", fillcolor="#dbeafe"];
    fda [label="FDA Import Alert 66-40\\nlive page + Wayback", fillcolor="#dbeafe"];
  }}
  cache [label="data/raw/\\ncommitted caches"];
  subgraph cluster_gen {{ label="2. generate (offline, seed {truth['seed']})"; fontname="Helvetica"; fontsize=11;
    fontcolor="#64748b"; style="rounded,dashed"; color="#cbd5e1";
    roots [label="Observed roots\\ngeopolitical · hazard · regulatory", fillcolor="#dbeafe"];
    synth [label="Synthetic drivers\\nMarkov chains · quarterly audits\\nfixed mitigations", fillcolor="#fde68a"];
    outcomes [label="Weekly outcomes\\nnoisy-OR + CPTs"];
    episodes [label="Disruption episodes\\nlognormal durations"];
    ship [label="Shipments\\nlognormal lead times"];
    demand [label="Demand\\ntrend · season · noise"];
  }}
  out [label="7 CSVs +\\nground_truth.json", fillcolor="#bbf7d0"];
  test [label="3. pytest\\nmodels vs truth", fillcolor="#bbf7d0"];
  gpr -> cache; gdacs -> cache; fda -> cache; cache -> roots;
  roots -> outcomes; synth -> outcomes; outcomes -> episodes; outcomes -> ship; demand -> ship;
  episodes -> out; ship -> out; demand -> out; out -> test;
}}"""

with ui.section("Pipeline", "From public data to validated tables", icon=":material/account_tree:"):
    st.markdown(
        "Three steps. Only the first touches the internet: `data/fetch_external.py` downloads the public "
        "data and caches it in `data/raw/`, which is committed. `data/generate_data.py` then rebuilds every "
        "table from those caches and the seed, and `pytest` checks that a fresh run reproduces the committed "
        "files byte for byte and that the models recover the true parameters."
    )
    st.graphviz_chart(PIPELINE, width="stretch")
    st.code(
        "python data/fetch_external.py   # 1. refresh the public-data caches (optional)\n"
        "python data/generate_data.py    # 2. rebuild the CSVs and ground_truth.json\n"
        "pytest                          # 3. reproducibility and validation checks",
        language="bash",
    )

# --- External data sources --------------------------------------------------------------
gpr_meta, gdacs_meta, fda_meta = (sources[f] for f in ("gpr_monthly.csv", "gdacs_events.csv", "fda_import_alert_66_40.csv"))
lo, hi = ext.FDA_COUNT_CUTOFFS
SOURCE_CARDS = [
    {
        "driver": "Geopolitical risk",
        "name": "Caldara & Iacoviello country GPR index",
        "url": gpr_meta["source_page"],
        "measures": "Share of newspaper articles about geopolitical tension and threats that mention the "
        "country, monthly.",
        "rule": f"Log, z-score against the country's own {ext.GPR_BASELINE[0][:4]}–{ext.GPR_BASELINE[1][:4]} "
        f"baseline, cut at z = {ext.GPR_Z_CUTOFFS[0]:g} and {ext.GPR_Z_CUTOFFS[1]:g} into low / medium / high. "
        "Each week takes its starting month's value.",
        "join": "Supplier's country (" + ", ".join(sorted(set(ext.SUPPLIER_COUNTRY.values()))) + ")",
        "file": "gpr_monthly.csv",
        "meta": gpr_meta,
    },
    {
        "driver": "Natural hazard",
        "name": "GDACS Orange and Red alerts",
        "url": "https://www.gdacs.org",
        "measures": "Earthquakes, tropical cyclones, floods, volcanoes and wildfires that the UN / EC "
        "Global Disaster Alert and Coordination System rated Orange or Red.",
        "rule": "yes when an alert's active dates overlap the week and its point is within the type's radius "
        "of the supplier's city ("
        + ", ".join(f"{t} {r} km" for t, r in ext.HAZARD_RADIUS_KM.items())
        + ", haversine distance).",
        "join": "Supplier's city",
        "file": "gdacs_events.csv",
        "meta": gdacs_meta,
    },
    {
        "driver": "Regulatory risk",
        "name": "FDA Import Alert 66-40 Red List",
        "url": fda_meta["source_url"],
        "measures": "Foreign drug firms whose shipments FDA detains without examination because they have "
        "not met drug GMPs. Rebuilt from monthly Internet Archive snapshots so firms removed since still count.",
        "rule": f"Count of the country's firms listed in the {ext.FDA_WINDOW_DAYS} days before the week: "
        f"0–{lo - 1} low, {lo}–{hi - 1} medium, {hi}+ high.",
        "join": "Supplier's country",
        "file": "fda_import_alert_66_40.csv",
        "meta": fda_meta,
    },
]

st.subheader("External data sources", anchor=False)
st.markdown(
    "The three drivers that describe the world outside the supplier come from public data. Each is joined "
    "to a fictional supplier through the real city it is placed in, then turned into a weekly state."
)
with st.grid(2, gap="small"):
    for src in SOURCE_CARDS:
        meta = src["meta"]
        with ui.card(height="stretch"):
            st.caption(src["driver"])
            st.markdown(f"**[{src['name']}]({src['url']})**")
            st.markdown(f"**Measures.** {src['measures']}")
            st.markdown(f"**Weekly state.** {src['rule']}")
            st.markdown(f"**Joined on.** {src['join']}")
            st.caption(
                f"`data/raw/{src['file']}`  \n{meta['rows']:,} rows"
                + (f", {meta['coverage'][0]} to {meta['coverage'][1]}" if "coverage" in meta else "")
                + f"  \nDownloaded {meta['downloaded_at_utc'][:10]}"
            )
            st.caption(meta["citation"])

geo_high = sw.assign(h=sw["geopolitical_risk"].eq("high")).groupby("supplier_id")["h"].mean()
reg_high = sw.assign(h=sw["regulatory_risk"].eq("high")).groupby("supplier_id")["h"].mean()
hazard_weeks = sw[sw["natural_hazard"].eq("yes")].groupby("supplier_id").size()
ui.takeaway(
    f"The real data gives the suppliers very different risk climates: **{geo_high.idxmax()}** spent "
    f"{geo_high.max():.0%} of weeks at high geopolitical risk and **{reg_high.idxmax()}** {reg_high.max():.0%} "
    f"at high regulatory risk, while natural hazards are rare ({int(hazard_weeks.sum())} supplier-weeks in "
    f"five years, {int(hazard_weeks.max())} of them at {hazard_weeks.idxmax()})."
)

# --- Markov chains ------------------------------------------------------------------------
st.subheader("Week to week: Markov chains", anchor=False)
st.markdown(
    "A **Markov chain** describes a driver that has a state each week (say, *financial stress: yes*) and "
    "moves to next week's state with fixed probabilities that depend only on this week's state. Each arrow "
    "below is one of those weekly transition probabilities; the arrows leaving a state add up to 1. The "
    "loop back to the same state is the chance of staying, which is why risk regimes persist for weeks or "
    "months instead of flickering on and off."
)
ui.equations(
    [
        (r"P_{ij} = \Pr(X_{t+1} = j \mid X_t = i), \qquad \textstyle\sum_j P_{ij} = 1",
         "The transition matrix: row *i* is this week's state, column *j* next week's."),
        (r"P = \begin{pmatrix} 1 - p_{\text{enter}} & p_{\text{enter}} \\ p_{\text{exit}} & 1 - p_{\text{exit}} \end{pmatrix}",
         "A two-state chain (off, on), as used for financial stress and capacity utilization."),
        (r"\pi P = \pi, \quad \textstyle\sum_i \pi_i = 1 \;\Rightarrow\; \pi_{\text{on}} = \dfrac{p_{\text{enter}}}{p_{\text{enter}} + p_{\text{exit}}}",
         "The long-run share of weeks in each state (the stationary distribution)."),
        (r"\mathbb{E}[\text{spell length in } i] = \dfrac{1}{1 - P_{ii}}",
         "How long a state lasts once entered, in weeks: spell lengths are geometric."),
        (r"\hat P_{ij} = \dfrac{n_{ij}}{\sum_k n_{ik}}",
         "Estimating a chain from data: $n_{ij}$ counts the weeks that went from *i* to *j* (maximum likelihood). "
         "The forecast on the Bayesian network page adds 0.5 to every count so unseen moves stay possible."),
    ],
    title="The Markov chain equations",
)


@st.fragment
def chains() -> None:
    sup = st.segmented_control(
        "Supplier", net.SUPPLIERS, default="SUP_INT", required=True, key="gen_chain_supplier",
    )
    own = sw[sw["supplier_id"] == sup]
    country = ext.SUPPLIER_COUNTRY[sup]
    st.caption(
        f"{sup}: {net.NODE_LOCATIONS[sup][0]}. Real-data chains are estimated from this supplier's "
        f"{len(own)} weeks; numbers in brackets count the transitions seen. Synthetic chains show the "
        "true probabilities the generator used."
    )

    def real_chain(driver: str, title: str, help_: str, name: str) -> None:
        states = net.BN_STATES[driver]
        counts = mk.transition_counts(own[driver], states)
        P = mk.transition_matrix([own[driver]], states, alpha=0)
        with ui.card(name=name, height="stretch"):
            st.markdown(f"**{title}** · estimated from real data", help=help_)
            st.graphviz_chart(chain_dot(states, P, counts), width="stretch")
            seen = ~np.isnan(P).any(axis=1)
            dwell = mk.mean_dwell(np.nan_to_num(P))
            st.caption(
                "Share of weeks: " + ", ".join(f"{s} {(own[driver] == s).mean():.0%}" for s in states)
                + ". Typical spell: "
                + ", ".join(f"{s} {weeks_text(d)}" for s, d, ok in zip(states, dwell, seen) if ok)
                + "."
            )

    def true_chain(driver: str, title: str, p_enter: float, p_exit: float, help_: str, name: str) -> None:
        states = net.BN_STATES[driver]
        P = mk.two_state(p_enter, p_exit)
        est = mk.transition_matrix([own[driver]], states, alpha=0)
        counts = mk.transition_counts(own[driver], states)
        pi = mk.stationary(P)
        with ui.card(name=name, height="stretch"):
            st.markdown(f"**{title}** · true chain (synthetic)", help=help_)
            st.graphviz_chart(chain_dot(states, P), width="stretch")
            fmt = lambda x: "–" if np.isnan(x) else f"{x:.3f}"  # noqa: E731
            st.table(
                pd.DataFrame(
                    {
                        "Truth": [f"{p_enter:.3f}", f"{p_exit:.3f}", f"{pi[1]:.0%}", weeks_text(1 / p_exit)],
                        "Estimated from data": [
                            f"{fmt(est[0, 1])} ({int(counts[0, 1])})",
                            f"{fmt(est[1, 0])} ({int(counts[1, 0])})",
                            f"{(own[driver] == states[1]).mean():.0%}",
                            weeks_text(1 / est[1, 0]) if counts[1].sum() and est[1, 0] > 0 else "–",
                        ],
                    },
                    index=[f"P(enter {states[1]})", f"P(leave {states[1]})", f"Share of weeks {states[1]}",
                           f"Typical {states[1]} spell"],
                )
            )

    with st.grid(2, gap="small", min_column_width=320):
        real_chain(
            "geopolitical_risk", "Geopolitical risk",
            f"Country GPR index for {country}, cut into low / medium / high each month.", "chain-geo",
        )
        real_chain(
            "regulatory_risk", "Regulatory risk (FDA)",
            f"FDA Import Alert 66-40 listings for {country} in the past year.", "chain-reg",
        )
        fin = synthetic["financial_stress"]["by_supplier"][sup]
        true_chain(
            "financial_stress", "Financial stress", fin["p_enter"], fin["p_exit"],
            "Each supplier has its own entry and exit probabilities; the chain starts from its long-run mix.",
            "chain-fin",
        )
        cap = synthetic["capacity_util"]
        true_chain(
            "capacity_util", "Capacity utilization", cap["p_enter"], cap["p_exit"],
            f"The same chain for every supplier: high utilization starts after about {1 / cap['p_enter']:.0f} "
            f"weeks of normal running and lasts about {1 / cap['p_exit']:.0f} weeks.",
            "chain-cap",
        )


chains()

# How well can five years of history pin a chain down? Compare the per-supplier and pooled estimates.
fin_truth = synthetic["financial_stress"]["by_supplier"]
fin_entries = {
    s: int(mk.transition_counts(g["financial_stress"], ["no", "yes"])[0, 1]) for s, g in sw.groupby("supplier_id")
}
cap_states = net.BN_STATES["capacity_util"]
cap_pooled = mk.transition_matrix([g["capacity_util"] for _, g in sw.groupby("supplier_id")], cap_states, alpha=0)
cap_true = synthetic["capacity_util"]
ui.takeaway(
    "Risk regimes are sticky: once a supplier is under financial stress it stays there for "
    f"{min(1 / v['p_exit'] for v in fin_truth.values()):.0f} to {max(1 / v['p_exit'] for v in fin_truth.values()):.0f} "
    f"weeks on average. That stickiness makes each supplier's own chain hard to estimate: in five years the "
    f"generator put suppliers into financial stress only {min(fin_entries.values())} to "
    f"{max(fin_entries.values())} times, so the per-supplier forecast chains carry real uncertainty. Pooling "
    f"all five suppliers, the capacity chain is recovered well: P(enter high) {cap_pooled[0, 1]:.3f} vs "
    f"{cap_true['p_enter']:.3f} true, P(leave) {cap_pooled[1, 0]:.3f} vs {cap_true['p_exit']:.3f}."
)

# --- Other synthetic drivers -----------------------------------------------------------------
st.subheader("Audits and mitigations", anchor=False)
left, right = st.columns(2, gap="medium")
with left, ui.card(height="stretch"):
    audit = synthetic["quality_audit"]
    st.markdown(
        "**Quality audit result**",
        help="Not a Markov chain: each quarter's result is a fresh draw, independent of the last one.",
    )
    st.caption(f"Redrawn every {audit['weeks_per_draw']} weeks from each supplier's own mix, independent of the last audit.")
    mix = pd.DataFrame(audit["p_by_supplier"]).T
    st.table(mix.map(lambda p: f"{p:.0%}").rename(columns=str.capitalize))
with right, ui.card(height="stretch"):
    st.markdown(
        "**Mitigations**",
        help="Fixed by design, not random: these are the levers the models are asked to evaluate.",
    )
    st.caption("Fixed per supplier: dual sourcing for the whole history, visibility from the week the "
               "data-sharing program reached the supplier.")
    vis_from = synthetic["visibility_from_week"]
    start = pd.Timestamp(net.START_DATE)
    st.table(
        pd.DataFrame(
            {
                "Dual sourced": ["yes" if synthetic["dual_sourced"][s] else "no" for s in net.SUPPLIERS],
                "Visibility from": [
                    "never" if vis_from[s] is None else
                    ("start" if vis_from[s] == 0 else f"{start + pd.Timedelta(weeks=vis_from[s]):%b %Y}")
                    for s in net.SUPPLIERS
                ],
            },
            index=net.SUPPLIERS,
        )
    )

# --- From drivers to outcomes ------------------------------------------------------------------
st.subheader("From drivers to outcomes", anchor=False)
st.markdown(
    "Each week, every active driver gets its own chance to start a disruption at the supplier (a "
    "**noisy-OR**): the disruption happens if any one of them fires, plus a small *leak* for causes the "
    "model does not name. The generator draws each trigger separately, so it knows which one caused each "
    "episode. Rejected lots work the same way with the audit, capacity and regulatory drivers. Late or "
    "short deliveries and downstream shortages then follow fixed conditional probability tables (CPTs)."
)
dm = truth["demand"]
ui.equations(
    [
        (r"\Pr(\text{disruption starts}) = 1 - (1 - \lambda)\prod_{k}(1 - q_k)^{x_k}",
         r"Noisy-OR: $\lambda$ is the leak, $q_k$ the chance that driver *k* alone starts a disruption, "
         r"$x_k = 1$ when the driver is in that state."),
        (r"D \sim \text{Lognormal}\big(\ln m_c + \ln v,\ \sigma^2\big), \quad \sigma = "
         f"{truth['disruption_duration']['sigma']}",
         f"Disruption length in weeks: median $m_c$ by cause, times $v = "
         f"{truth['disruption_duration']['visibility_multiplier']}$ when the supplier is in the visibility program "
         "(found and worked around sooner). A trigger during a running episode is absorbed into it."),
        (rf"\text{{demand}}_t = {dm['base_per_week']:g} \cdot {1 + dm['trend_per_year']:g}^{{t/52}} \cdot "
         rf"\big(1 + {dm['season_amplitude']:g} \sin \tfrac{{2\pi t}}{{52}}\big) \cdot s_t \cdot \varepsilon_t",
         f"Weekly demand: {dm['trend_per_year']:.0%} yearly growth, a ±{dm['season_amplitude']:.0%} seasonal "
         f"cycle, a {dm['spike_multiplier']:g}× spike in {dm['spike_probability']:.1%} of weeks ($s_t$) and "
         rf"lognormal noise $\varepsilon_t$ with {dm['cv']:.0%} CV, split "
         + " / ".join(f"{v:.0%}" for v in dm["dc_share"].values())
         + " across " + ", ".join(dm["dc_share"]) + "."),
        (r"L \sim \text{Lognormal}(\mu, \sigma^2) \text{ with mean and sd of the lane}",
         "Lead times; a late or short delivery stretches the lead time 1.5–2.5× and cuts the quantity to 30–80%."),
    ],
    title="The outcome equations",
)

TRIGGER_LABEL = {"leak": "Leak (unnamed causes)"}
left, right = st.columns(2, gap="medium")
for col, child, title in [
    (left, "supply_disruption", "Supply disruption starts"),
    (right, "quality_failure", "Quality failure (lot rejected)"),
]:
    rows = []
    for driver, val in triggers[child].items():
        if driver == "leak":
            rows.append({"Driver": TRIGGER_LABEL["leak"], "State": "always", "Weekly trigger": val})
            continue
        for state, q in val.items():
            if q > 0:
                rows.append({"Driver": net.BN_LABELS[driver], "State": state, "Weekly trigger": q})
    with col, ui.card(height="stretch"):
        st.markdown(f"**{title}**", help="Chance that this driver, on its own, fires in a given week.")
        st.table(pd.DataFrame(rows).assign(**{"Weekly trigger": lambda d: d["Weekly trigger"].map("{:.3f}".format)})
                 .set_index("Driver"))


def cpt_frame(cpt: dict, names: dict, p_label: str, fmt: str) -> pd.DataFrame:
    """A CPT from ground_truth.json ('parent=state,...' -> P(yes)) as a table, one column per parent."""
    parents = [dict(kv.split("=") for kv in key.split(",")) for key in cpt]
    return pd.DataFrame(parents).rename(columns=names).assign(**{p_label: [fmt.format(p) for p in cpt.values()]})


cpts = truth["cpts_p_yes"]
p_dis = pd.Series(cpts["supply_disruption"])
late = pd.Series(cpts["late_short_delivery"])
stock = pd.Series(cpts["downstream_stockout"])
left, right = st.columns(2, gap="medium")
with left, ui.card(height="stretch"):
    st.markdown("**Late or short delivery**", help="P(late or short delivery = yes | parents).")
    st.table(
        cpt_frame(cpts["late_short_delivery"], {"supply_disruption": "Disruption", "quality_failure": "Lot rejected",
                                                "dual_sourced": "Dual sourced"}, "P(late or short)", "{:.2f}")
        .set_index("Disruption")
    )
with right, ui.card(height="stretch"):
    st.markdown("**Downstream shortage**", help="P(downstream stockout = yes | parents).")
    st.table(
        cpt_frame(cpts["downstream_stockout"], {"late_short_delivery": "Late or short", "visibility": "Visibility"},
                  "P(shortage)", "{:.3f}").set_index("Late or short")
    )
    dur = truth["disruption_duration"]["median_wk_by_cause"]
    st.markdown(
        "**Disruption length by cause**",
        help="True median of the lognormal for a supplier outside the visibility program, against the median "
        "of the generated episodes (which include some shortened by visibility).",
    )
    observed = events.groupby("cause")["duration_wk"].agg(["size", "median"])
    st.table(
        pd.DataFrame(
            {
                "True median (wk)": [f"{m:g}" for m in dur.values()],
                "Episodes": [str(int(observed["size"].get(c, 0))) for c in dur],
                "Observed median (wk)": [f"{observed['median'].get(c, np.nan):g}" for c in dur],
            },
            index=[c.replace("_", " ").capitalize() for c in dur],
        )
    )

ui.takeaway(
    f"A supplier with every driver calm starts a disruption in {p_dis.min():.1%} of weeks; with every driver "
    f"at its worst, {p_dis.max():.0%}, about {p_dis.max() / p_dis.min():.0f} times as often. Mitigations "
    f"act downstream: dual sourcing cuts the chance a disruption becomes a late delivery from "
    f"{late['supply_disruption=yes,quality_failure=no,dual_sourced=no']:.0%} to "
    f"{late['supply_disruption=yes,quality_failure=no,dual_sourced=yes']:.0%}, and visibility cuts the chance a "
    f"late delivery becomes a shortage from {stock['late_short_delivery=yes,visibility=no']:.0%} to "
    f"{stock['late_short_delivery=yes,visibility=yes']:.0%}. These are the numbers the Bayesian network has "
    "to recover from the data alone."
)

ui.up_next("pages/8_Data_Generation.py")
ui.data_sources_footer()
