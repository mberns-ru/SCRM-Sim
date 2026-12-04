"""Build the technical reference of the dashboard: one Markdown document for readers and one JSON line per
section for the chatbot's retriever.

Run from the project root, after `python data/generate_data.py`:

    python docs/reference/build_reference.py

Every number is computed here from the same model code the dashboard runs (risk/), with the same seeds and
run counts, so the reference always agrees with the pages. tests/test_reference.py fails when the committed
files no longer match what this script produces.

Each `###` section is written to stand on its own when retrieved: it names its subject in full, states its
numbers with units, and carries metadata (id, page, kind).
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import bio_content as bio  # noqa: E402
import ui  # noqa: E402  (page list, papers and data references; no Streamlit calls at import)
from risk import bayes_net as bn  # noqa: E402
from risk import data as rdata  # noqa: E402
from risk import external as ext  # noqa: E402
from risk import markov  # noqa: E402
from risk import monte_carlo as mc  # noqa: E402
from risk import network as net  # noqa: E402
from risk import simulator as sim  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
MD_FILE = OUT_DIR / "technical_reference.md"
CHUNKS_FILE = OUT_DIR / "reference_chunks.jsonl"
KINDS = {"overview", "result", "data", "method", "assumption", "validation", "how-to", "limitation", "glossary",
         "engineering", "bio", "literature"}
MC_RUNS = 5000  # the Monte Carlo page's default


# --- Formatting --------------------------------------------------------------------------------
def pct(x: float, d: int = 0) -> str:
    return f"{x * 100:.{d}f}%"


def money(x: float) -> str:
    return f"${x / 1e6:,.1f}M"


def table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def sup_name(s: str) -> str:
    place = net.NODE_LOCATIONS[s][0]
    role = next(n[1] for n in net.NODES if n[0] == s)
    return f"{s} ({role.lower()}, {place})"


# --- Facts ----------------------------------------------------------------------------------------
class Facts:
    """Every number the reference states, computed once from the models."""

    def __init__(self):
        t = self.tables = rdata.load_tables()
        self.sw = t["supplier_weekly"]
        self.events = t["disruption_events"]
        with open(net.DATA_DIR / "ground_truth.json", encoding="utf-8") as f:
            self.truth = json.load(f)
        with open(ext.SOURCES_FILE, encoding="utf-8") as f:
            self.sources = json.load(f)

        # Bayesian network (same calls as app_data / the Bayesian network page).
        self.model, self.noisy_or = bn.fit(self.sw)
        self.sens = bn.sensitivity(self.model, "supply_disruption")
        self.sens_q = bn.sensitivity(self.model, "quality_failure")
        self.cmp = bn.compare_to_truth(self.model, self.sw, self.truth)
        self.diag = bn.diagnose(self.model, "downstream_stockout")
        self.pred = bn.holdout_forecast(self.sw)
        self.scores = bn.brier_scores(self.pred)
        self.calib = bn.calibration(self.pred)
        self.triggers = bn.noisy_or_table(self.noisy_or, self.truth)
        p_dis, p_q, self.handoff = bn.handoff(self.model, self.sw, net.HORIZON_START)
        self.handoff = self.handoff.set_index("supplier_id")
        pess = bn.handoff(self.model, self.sw, net.HORIZON_START, overrides=bn.pessimistic_overrides(["SUP_INT"]))[2]
        self.pess_sup_int = float(pess.set_index("supplier_id").loc["SUP_INT", "p_disruption_year"])

        # Monte Carlo (same calls and run counts as the Monte Carlo page).
        self.inputs = mc.build_inputs(t, p_dis, p_q, self.handoff.reset_index())
        _, summary = mc.run_scenarios(self.inputs, n_runs=MC_RUNS)
        self.mc = summary.set_index("scenario")
        self.base = self.mc.loc["Baseline"]
        mit = self.mc.drop("Baseline")
        self.best = mit["revenue_at_risk_mean"].idxmin()
        self.sweep = mc.safety_stock_sweep(self.inputs)
        match = self.sweep[self.sweep["revenue_at_risk_mean"] <= self.mc.loc[self.best, "revenue_at_risk_mean"]]
        self.sweep_match = int(match["safety_stock_wk"].iloc[0]) if len(match) else None
        self.stress = mc.stress_test(self.inputs)
        self.stress_dual = mc.stress_test(self.inputs, next(s for s in mc.SCENARIOS if s.name == "Dual-source intermediate"))
        self.checks = mc.validate(self.inputs, self.truth)

        # Scenario simulator: the recommended sequence for every preselected threat.
        self.threats = []
        for threat in sim.THREATS:
            inputs = (self.inputs if not threat.overrides else
                      mc.build_inputs(t, *bn.handoff(self.model, self.sw, net.HORIZON_START,
                                                     overrides=threat.override_dict())))
            cache: dict = {}

            def summarize(applied, inputs=inputs, threat=threat, cache=cache):
                key = tuple(sorted(applied))
                if key not in cache:
                    result = mc.simulate(inputs, sim.plan_scenario(threat, applied), sim.SIM_RUNS)
                    cache[key] = (result, mc.summarize(result))
                return cache[key][1]

            path = sim.recommended_path(summarize)
            first = sim.recommend(summarize([]), {m: summarize([m]) for m in sim.MITIGATIONS})
            base_result = cache[()][0]
            self.threats.append({
                "threat": threat, "path": path, "before": summarize([]), "after": summarize(path),
                "options": first.options, "worst_week": sim.worst_week(base_result),
                "worst_p": float(base_result["p_stockout_week"].max()),
            })

        # History facts (same as the Data page).
        ev = self.events
        self.weeks_down = ev.groupby("node_id")["duration_wk"].sum()
        ships = t["shipments"]
        self.supplier_ships = ships[ships["from_node"].str.startswith("SUP")]
        demand = t["demand_weekly"].groupby("week")["demand_units"].sum()
        self.demand_first, self.demand_last = demand.head(52).mean(), demand.tail(52).mean()


# --- Sections ----------------------------------------------------------------------------------------
@dataclass
class Section:
    id: str
    group: str
    title: str
    kind: str
    body: str


GROUPS = [
    ("overview", "Overview", None,
     "What the project is, the bottom line and how the dashboard is organized."),
    ("problem", "Problem", "pages/3_Problem.py",
     "Product X, its supply network and the three questions the analysis answers."),
    ("data", "Data", "pages/4_Data.py",
     "The five-year history: tables, disruptions, shipments and demand."),
    ("generation", "Data generation", "pages/8_Data_Generation.py",
     "How the data was made: three real public data sources, Markov chains and the ground-truth model."),
    ("methods", "Methods", "pages/5_Approaches.py",
     "Why a Bayesian network and a Monte Carlo simulation, how they connect and how they are validated."),
    ("bn", "Bayesian network", "pages/6_Bayesian_Network.py",
     "Which suppliers are likely to be disrupted next year, and why."),
    ("mc", "Monte Carlo simulation", "pages/7_Monte_Carlo.py",
     "How much supply is at risk next year, and which mitigation helps most."),
    ("simulator", "Scenario simulator", "pages/9_Simulator.py",
     "What-if threats, their spread through the network week by week, and the recommended mitigations."),
    ("summary", "Executive summary", "pages/10_Executive_Summary.py",
     "The findings and recommendations on one page."),
    ("engineering", "Engineering and workflow", "pages/2_Workflow.py",
     "How the project was built, tested and documented."),
    ("bio", "Bio", "pages/1_Personal_Bio.py", "The author of the project."),
    ("glossary", "Glossary", None, "Terms used across the dashboard, defined once."),
    ("limitations", "Limitations and next steps", None, "What the analysis does not cover yet."),
    ("literature", "Literature and data sources", None, "Papers and public data the project draws on."),
]
GROUP = {g[0]: g for g in GROUPS}


def build_sections(F: Facts) -> list[Section]:
    S: list[Section] = []

    def add(group, sid, title, kind, body):
        assert kind in KINDS, kind
        S.append(Section(f"{group}.{sid}", group, title, kind, body.strip()))

    sw, ev, base, mcs = F.sw, F.events, F.base, F.mc
    top = F.handoff["p_disruption_year"].sort_values(ascending=False)
    best_row = mcs.loc[F.best]
    n_sup = len(net.SUPPLIERS)
    first_steps = [r["path"][0] for r in F.threats if r["path"]]
    lead = max(set(first_steps), key=first_steps.count) if first_steps else None
    by_key = {r["threat"].key: r for r in F.threats}

    # ===== Overview =====
    add("overview", "about", "About the project", "overview", f"""
The Product X supply risk dashboard is a technical data science project by {bio.NAME}, built as a Streamlit
app. The project quantifies supply chain risk for a fictional
single-product pharmaceutical network called {net.PRODUCT}: which suppliers are likely to be disrupted in
the next 52 weeks and why (a Bayesian network), how much supply is at risk (a Monte Carlo simulation), and
which mitigation buys the most risk reduction (scenario comparison and a recommendation rule).

{net.PRODUCT}, its suppliers and its sites are fictional and do not imitate any real company's sites or suppliers.
Three risk drivers are real public data joined on each supplier's city or country: geopolitical risk
(Caldara & Iacoviello GPR index), natural hazards (GDACS disaster alerts) and regulatory risk (FDA Import
Alert 66-40). Everything else, including every outcome downstream of those drivers, is sampled from a known
ground-truth model (seed {net.SEED}), so every method can be validated against the true answer.
The history covers {net.N_WEEKS} weeks from {net.START_DATE}; the forecast year starts {net.HORIZON_START}.
""")
    add("overview", "bottom_line", "Bottom line of the analysis", "result", f"""
Bottom line of the Product X analysis for the forecast year starting {net.HORIZON_START}:

- SUP_INT, the single-source key intermediate supplier in Shanghai, has a {pct(top['SUP_INT'])} chance of
  at least one disruption in the next 52 weeks (Bayesian network forecast), the highest of the
  {n_sup} suppliers.
- With today's network the Monte Carlo simulation ({MC_RUNS:,} simulated years) gives an expected fill rate
  of {pct(base['fill_rate_mean'], 1)}, a {pct(base['p_any_stockout'])} chance of at least one stockout week,
  expected lost sales of {money(base['revenue_at_risk_mean'])}, a 95% value at risk of
  {money(base['revenue_at_risk_var95'])}, a 95% CVaR of {money(base['revenue_at_risk_cvar95'])}, and
  {base['patient_weeks_lost_mean']:,.0f} expected patient-weeks of therapy lost.
- {F.best} is the most effective single mitigation: expected lost sales fall to
  {money(best_row['revenue_at_risk_mean'])} and P(any stockout) to {pct(best_row['p_any_stockout'])}.
  {f"Safety stock alone needs {F.sweep_match} weeks to match it." if F.sweep_match else "Even 8 weeks of safety stock does not match it."}
- In the scenario simulator, {lead} is the first recommendation in {first_steps.count(lead)} of
  {len(F.threats)} threat scenarios.
""")
    nav = "\n".join(f"- **{title}** (`{path}`): {summary}" for path, title, summary in ui.PAGES)
    add("overview", "navigation", "Pages of the dashboard and how to navigate", "how-to", f"""
The Product X dashboard has {len(ui.PAGES)} pages, grouped in the sidebar as Analysis (Problem, Data, Data
generation, Methods), Models (Bayesian network, Monte Carlo, Scenario simulator), Summary (Executive
summary) and About (Bio, Workflow). Data generation is a subpage of Data and is shown indented under it.
Each page ends with Back and Next links in this order:

{nav}

Each section of an analysis page ends with a green "Key finding" callout computed from the data, so it
stays true when the data is regenerated. Equations sit in collapsed "The equations" expanders.
""")

    # ===== Problem =====
    facts = ("3 manufacturing steps; 4 suppliers plus 1 qualified backup; 2 single-source suppliers; "
             "3 distribution centers; about 1,000 packs a week; 1 pack = 4 weeks of therapy")
    add("problem", "product_x", f"{net.PRODUCT} and why its supply is at risk", "overview", f"""
{net.PRODUCT} is a fictional specialty drug. Suppliers ship starting materials to an API site in Cork,
Ireland; the API is formulated in Raleigh and packaged in Dallas (US), then shipped to distribution centers
in Boston, Reno and Amsterdam. Two suppliers are the only source of their material: SUP_API_A (API starting
material, Hyderabad, India) and SUP_INT (key intermediate, Shanghai, China). SUP_INT has had elevated
geopolitical risk in almost every month since 2021 on the Caldara & Iacoviello index. A shortage means
patients miss therapy. Key facts: {facts}. A pack sells for ${net.PACK_PRICE_USD:,} and covers
{net.PATIENT_WEEKS_PER_PACK} weeks of therapy.
""")
    node_rows = [[n[0], n[1], net.NODE_LOCATIONS[n[0]][0], f"{n[4]:,}" if n[4] else "n/a",
                  "yes" if n[5] else "no", "yes" if n[6] else "no (qualified backup)"] for n in net.NODES]
    lane_rows = [[f"{a} → {b}", m, f"{lt:g}", f"{sd:g}"] for a, b, m, lt, sd in net.LANES]
    add("problem", "network", f"The {net.PRODUCT} supply network: nodes and lanes", "data", f"""
The {net.PRODUCT} network has {len(net.NODES)} nodes: {n_sup} suppliers, 3 manufacturing sites and 3
distribution centers. All flows are counted in finished-pack equivalents (inputs are consumed 1:1).
SUP_INT_B (Milan, Italy) is the qualified EU backup for the key intermediate; it is not used for
{net.PRODUCT} today, and its capacity of 800 packs a week is about 70% of forecast-year demand, so it cannot
fully replace SUP_INT in a long outage. The cities are illustrative; the sites are fictional.

{table(["Node", "Role", "City", "Capacity (packs/week)", "Single source", "Active today"], node_rows)}

Lanes and planned lead times (weeks):

{table(["Lane", "Mode", "Mean", "SD"], lane_rows)}

Demand is split across the distribution centers as DC_USE 45%, DC_USW 30%, DC_EU 25%.
""")
    add("problem", "questions", "The three questions the analysis answers", "overview", """
The Product X analysis answers three questions for the next 52 weeks:

1. **Who is most likely to be disrupted, and why?** Answered by the Bayesian network: P(disruption) per
   supplier and the drivers behind it.
2. **How much supply is at risk?** Answered by the Monte Carlo simulation: fill rate, the chance of a
   stockout, patient-weeks lost and revenue at risk (value at risk and CVaR).
3. **Which mitigation helps most?** Answered by Monte Carlo scenarios and the scenario simulator: dual
   sourcing the intermediate, extra safety stock and supplier visibility, compared on the same random draws.

Supply chain risk covers both the chance that something goes wrong and how much it costs when it does
(Wang & Jie, 2019); for a medicine the cost is counted in patients as well as dollars.
""")

    # ===== Data =====
    otif = F.supplier_ships["on_time_in_full"].mean()
    add("data", "summary", "Five years of history in numbers", "result", f"""
The Product X history covers {net.N_WEEKS} weeks ({net.START_DATE} to the end of 2025) for {n_sup} suppliers:
{len(sw):,} supplier-weeks of risk monitoring. There were {len(ev)} disruption episodes (times a supplier
stopped shipping), about one every {net.N_WEEKS / len(ev):.0f} weeks; a new trigger during an ongoing
disruption is counted as part of the same episode. The median episode lasted
{ev['duration_wk'].median():.0f} weeks, and {pct(otif, 1)} of supplier shipments arrived on time, in full
and passed quality inspection. Demand grew {pct(F.demand_last / F.demand_first - 1)} from the first year
({F.demand_first:,.0f} packs a week on average) to the last ({F.demand_last:,.0f}).
""")
    rows = []
    for s in net.SUPPLIERS:
        e = ev[ev["node_id"] == s]
        causes = e.groupby("cause")["duration_wk"].sum().sort_values(ascending=False)
        rows.append([s, len(e), int(F.weeks_down.get(s, 0)),
                     ", ".join(f"{c.replace('_', ' ')} {w}" for c, w in causes.items()) or "none"])
    cause_rows = [[c.replace("_", " "), int(n), f"{m:.0f}"] for c, (n, m) in
                  ev.groupby("cause")["duration_wk"].agg(["size", "median"]).sort_values("size", ascending=False).iterrows()]
    top_sup = F.weeks_down.idxmax()
    add("data", "disruptions", "Disruption episodes by supplier and cause", "result", f"""
Disruption episodes in the Product X history, {net.START_DATE[:4]}–2025, by supplier (weeks down = total
weeks the supplier could not ship; causes listed with their weeks):

{table(["Supplier", "Episodes", "Weeks down", "Weeks by cause"], rows)}

By cause (median length in weeks):

{table(["Cause", "Episodes", "Median weeks"], cause_rows)}

{top_sup} accounts for {pct(F.weeks_down[top_sup] / F.weeks_down.sum())} of all supplier-weeks lost. Because
SUP_INT is a single source, it is the supplier to model first. On the Data page, a map and a Gantt timeline
show every episode; dragging along the timeline, or the Previous / Next buttons, moves through the five
years and highlights the suppliers down in the chosen week.
""")
    catalog = []
    for name in rdata.TABLE_NAMES:
        desc, cols = rdata.TABLE_DOCS[name]
        df = F.tables[name]
        catalog.append(f"**{name}.csv** ({len(df):,} rows): {desc}\n\n"
                       + "\n".join(f"- `{c}`: {d}" for c, d in cols.items()))
    add("data", "catalog", "The data files and their columns", "data", f"""
The Product X dataset is a set of CSV files in `data/` written by `data/generate_data.py`, plus
`ground_truth.json` (the true parameters, for validation only). Each file and its columns:

""" + "\n\n".join(catalog))

    # ===== Data generation =====
    gpr_rows, haz_rows, reg_rows = [], [], []
    for s in net.SUPPLIERS:
        d = sw[sw["supplier_id"] == s]
        g = d["geopolitical_risk"].value_counts(normalize=True)
        gpr_rows.append([s, ext.SUPPLIER_COUNTRY[s], pct(g.get("low", 0)), pct(g.get("medium", 0)), pct(g.get("high", 0))])
        haz_rows.append([s, net.NODE_LOCATIONS[s][0], int((d["natural_hazard"] == "yes").sum())])
        r = d["regulatory_risk"].value_counts()
        reg_rows.append([s, ext.SUPPLIER_COUNTRY[s], int(r.get("low", 0)), int(r.get("medium", 0)), int(r.get("high", 0))])
    src = F.sources
    add("generation", "pipeline", "How the Product X data is produced", "engineering", f"""
The Product X data comes from a three-step pipeline. Step 1, `python data/fetch_external.py`, is the only
code that downloads anything: it refreshes the public-data caches in `data/raw/` (GPR index, GDACS events,
FDA Import Alert 66-40 listings) and records URLs, download times, citations and row counts in
`data/raw/SOURCES.json`. Step 2, `python data/generate_data.py`, rebuilds every CSV and `ground_truth.json`
from those caches without network access, seeded ({net.SEED}) and deterministic. Step 3, `pytest`, runs the
test suite; a test fails if the generator's output no longer matches the committed CSVs. The three real
drivers are joined to each supplier through its city or country; every other driver and every outcome is
sampled from the ground-truth model. The caches run into 2026 for a later backtest, but the generator only
uses the {net.N_WEEKS} history weeks.
""")
    add("generation", "geopolitical", "Geopolitical risk driver (real data: GPR index)", "data", f"""
The geopolitical_risk driver of each Product X supplier is real data: the Caldara & Iacoviello (2022) country
geopolitical risk index (GPR) for the supplier's country ({", ".join(f"{s} {c}" for s, c in ext.SUPPLIER_COUNTRY.items())}).
The monthly share-of-articles series is log-transformed (it is right-skewed), z-scored against the
country's own {ext.GPR_BASELINE[0][:4]}–{ext.GPR_BASELINE[1][:4]} baseline, and cut at z = {ext.GPR_Z_CUTOFFS[0]:g}
and {ext.GPR_Z_CUTOFFS[1]:g} into low / medium / high; each week takes the value of the month it starts in.
The cache has {src['gpr_monthly.csv']['rows']} months. Share of 2021–2025 weeks in each state:

{table(["Supplier", "Country", "Low", "Medium", "High"], gpr_rows)}

China is medium or high in almost every month; Poland is often high because of the war in Ukraine.
""")
    radius = ", ".join(f"{k} {v} km" for k, v in ext.HAZARD_RADIUS_KM.items())
    add("generation", "natural_hazard", "Natural hazard driver (real data: GDACS alerts)", "data", f"""
The natural_hazard driver of each Product X supplier is real data from GDACS (Global Disaster Alert and
Coordination System) Orange and Red alerts for earthquakes (EQ), tropical cyclones (TC), floods (FL),
volcanoes (VO) and wildfires (WF); droughts are excluded because they are regional. A supplier-week is "yes"
when an event's active dates overlap the week and the GDACS event point is within a radius of the supplier's
city (haversine distance): {radius}. The radii are judgment values, not calibrated: the starting values gave
too few hazard weeks, so they were widened, and the wider radius also stands in for indirect disruption
(ports, roads, power, sub-suppliers). Cyclone wind-footprint polygons are implemented but switched off.
The cache has {src['gdacs_events.csv']['rows']} events. Hazard supplier-weeks in 2021–2025:

{table(["Supplier", "City", "Hazard weeks"], haz_rows)}
""")
    lo, hi = ext.FDA_COUNT_CUTOFFS
    fda = src["fda_import_alert_66_40.csv"]
    add("generation", "regulatory", "Regulatory risk driver (real data: FDA Import Alert 66-40)", "data", f"""
The regulatory_risk driver of each Product X supplier is real data from FDA Import Alert 66-40, the Red List
of firms whose drug shipments are detained without examination because they have not met drug GMPs.
`fetch_external.py` parses the live page plus one Internet Archive snapshot per month since 2019-06
({len(fda['snapshots_used'])} snapshots) and keeps every listing, so firms removed since still count; the
cache has {fda['rows']} listings, {fda['rows_on_current_list']} on today's list. The weekly state is the number
of the country's firms listed in the {ext.FDA_WINDOW_DAYS} days before the week: under {lo} low, {lo}–{hi - 1}
medium, {hi}+ high (fixed cutoffs, because Poland, Italy and the US are almost always 0). Import alerts
target foreign firms, so SUP_PKG (US) stays low and domestic GMP problems are not captured; listings in
2020–21 are low partly because FDA paused foreign inspections during COVID. Supplier-weeks by state:

{table(["Supplier", "Country", "Low", "Medium", "High"], reg_rows)}

In the ground truth, regulatory risk raises the chance of a disruption (an import hold, cause
"regulatory") and of a rejected lot.
""")
    sd = F.truth["synthetic_drivers"]
    fin_rows = []
    for s, p in sd["financial_stress"]["by_supplier"].items():
        P = markov.two_state(p["p_enter"], p["p_exit"])
        fin_rows.append([s, f"{p['p_enter']:.3f}", f"{p['p_exit']:.3f}", pct(markov.stationary(P)[1], 1),
                         f"{markov.mean_dwell(P)[1]:.0f}"])
    cap = sd["capacity_util"]
    Pc = markov.two_state(cap["p_enter"], cap["p_exit"])
    audit_rows = [[s, pct(q["pass"]), pct(q["marginal"]), pct(q["fail"])] for s, q in sd["quality_audit"]["p_by_supplier"].items()]
    add("generation", "markov", "Markov chains for the simulated drivers", "method", f"""
The Product X drivers that are not real data are simulated as Markov chains: each week the state depends
only on last week's state, through a transition matrix $P_{{ij}} = P(X_{{t+1}} = j \\mid X_t = i)$. A two-state
chain is set by the chance of entering the bad state ($p_{{enter}}$) and of leaving it ($p_{{exit}}$); its
long-run share of bad weeks is the stationary probability $\\pi_1 = p_{{enter}} / (p_{{enter}} + p_{{exit}})$
and a bad spell lasts $1 / p_{{exit}}$ weeks on average.

Financial stress (per supplier, true parameters):

{table(["Supplier", "p_enter", "p_exit", "Long-run share stressed", "Mean spell (weeks)"], fin_rows)}

Capacity utilization (same chain for every supplier): p_enter {cap['p_enter']}, p_exit {cap['p_exit']},
long-run share high {pct(markov.stationary(Pc)[1], 1)}, mean high spell {markov.mean_dwell(Pc)[1]:.1f} weeks.

Quality audits are redrawn every {sd['quality_audit']['weeks_per_draw']} weeks (quarterly), independent of the
previous result:

{table(["Supplier", "Pass", "Marginal", "Fail"], audit_rows)}

On the Data generation page, the geopolitical and regulatory chains are estimated from each supplier's real
history (maximum likelihood, with transition counts), and the financial and capacity chains are shown as the
true generator next to the estimate from the generated data.
""")
    vis = sd["visibility_from_week"]
    add("generation", "mitigations_history", "Dual sourcing and visibility in the history", "data", f"""
In the Product X history, dual_sourced is fixed per supplier: {", ".join(f"{s} {'yes' if v else 'no'}" for s, v in sd['dual_sourced'].items())}.
The two single-source suppliers (SUP_API_A and SUP_INT) are not dual sourced. The visibility program
(sharing inventory and forecast data) starts at a given week per supplier:
{", ".join(f"{s} {'never' if w is None else ('from the start' if w == 0 else f'from week {w}')}" for s, w in vis.items())}.
Visibility shortens disruptions in the ground truth (durations multiplied by
{F.truth['disruption_duration']['visibility_multiplier']}).
""")
    trig_rows = []
    for event, spec in F.truth["noisy_or_triggers"].items():
        trig_rows.append([net.BN_LABELS[event], "background (leak)", f"{spec['leak']:.3f}"])
        for driver, states in spec.items():
            if driver == "leak":
                continue
            for state, q in states.items():
                if q > 0:
                    trig_rows.append([net.BN_LABELS[event], f"{net.BN_LABELS[driver]} = {state}", f"{q:.3f}"])
    add("generation", "noisy_or_truth", "True trigger probabilities (noisy-OR ground truth)", "data", f"""
In the Product X ground truth, a disruption starts and a lot is rejected through a noisy-OR model: each
active driver independently triggers the event with its own weekly probability, plus a small background
(leak) probability, and the event happens if any one triggers:
$P(Y = 1 \\mid x) = 1 - (1 - q_0) \\prod_i (1 - q_{{i, x_i}})$. A driver at its baseline state adds nothing.
True weekly trigger probabilities:

{table(["Event", "Driver state", "Weekly trigger probability"], trig_rows)}
""")
    cpt = F.truth["cpts_p_yes"]
    late_rows = [[k.replace(",", ", "), f"{v:.3f}"] for k, v in cpt["late_short_delivery"].items()]
    so_rows = [[k.replace(",", ", "), f"{v:.3f}"] for k, v in cpt["downstream_stockout"].items()]
    dur = F.truth["disruption_duration"]
    dur_rows = [[c.replace("_", " "), f"{m:g}"] for c, m in dur["median_wk_by_cause"].items()]
    add("generation", "downstream_truth", "True downstream probabilities and disruption lengths", "data", f"""
Downstream of the triggers, the Product X ground truth uses full conditional probability tables (CPTs).
P(late or short delivery = yes):

{table(["Condition", "P(yes)"], late_rows)}

P(downstream stockout = yes):

{table(["Condition", "P(yes)"], so_rows)}

Disruption lengths are lognormal by cause with sigma {dur['sigma']} (log scale); true median weeks by cause:

{table(["Cause", "Median weeks"], dur_rows)}

Visibility multiplies a disruption's length by {dur['visibility_multiplier']}. Demand starts at
{F.truth['demand']['base_per_week']:,.0f} packs a week, grows {pct(F.truth['demand']['trend_per_year'])} a year,
has a ±{pct(F.truth['demand']['season_amplitude'])} yearly cycle, weekly noise CV {F.truth['demand']['cv']} and
spikes of {F.truth['demand']['spike_multiplier']}× in {pct(F.truth['demand']['spike_probability'], 1)} of weeks.
""")

    # ===== Methods =====
    add("methods", "pipeline", "How the Bayesian network and the Monte Carlo fit together", "method", """
The Product X analysis chains two models. The Bayesian network (Lawrence et al., 2020) learns from the
five-year history why disruptions happen and turns each supplier's current risk picture into a weekly
P(disruption) and P(lot rejected) for the next 52 weeks: the hand-off. The Monte Carlo simulation (Schmitt &
Singh, 2009) takes the hand-off, plus lead times, disruption lengths and demand fitted from history and the
inventory policy, and plays the year forward week by week thousands of times to measure how much supply is
at risk and to compare mitigations (dual sourcing, safety stock, visibility). The scenario simulator adds
what-if threats on top of both models and recommends mitigations. This follows the risk management cycle
of identification, assessment, modelling, mitigation and monitoring (Vishnu et al., 2019).
""")
    tax_rows = [[net.BN_LABELS[k], *v] for k, v in net.RISK_TAXONOMY.items()]
    add("methods", "taxonomy", "Risk drivers mapped to the literature taxonomies", "method", f"""
Each Product X risk driver in the Bayesian network is labelled with its category in two risk taxonomies from
the literature, Jaberidoost et al. (2013) for pharmaceutical supply chains and Wang & Jie (2019):

{table(["Driver", "Data source", "Jaberidoost et al. (2013)", "Wang & Jie (2019)"], tax_rows)}

Mitigations follow Wang & Jie (2019): dual sourcing is flexibility, supplier visibility is visibility, and
safety stock is redundancy. Jaberidoost et al. (2013) list regulatory risk among the most often cited pharma
risks, which is why the FDA driver was added.
""")
    sc_rows = [[s.name, s.description] for s in mc.SCENARIOS]
    add("methods", "scenarios", "Mitigation scenarios compared", "method", f"""
The Product X Monte Carlo compares these mitigation scenarios on the same random draws:

{table(["Scenario", "What changes"], sc_rows)}

It also sweeps finished-goods safety stock from 2 to 8 weeks and runs an outage stress test. The scenario
simulator combines the same three mitigations (dual-source intermediate, +4 weeks safety stock, visibility for
all suppliers) and recommends them in order.
""")
    add("methods", "validation_strategy", "How the models are validated", "validation", """
Because the Product X data is generated from a known model, both models are validated against the truth in
`ground_truth.json`. The Bayesian network's learned conditional probabilities are compared with the true
ones, and its forecasts are scored on a held-out last year (52 weeks) with the Brier score, a skill score
against a constant base-rate forecast, and a calibration table. The Monte Carlo is checked with no
disruptions (it must serve 100% of demand with inventory matching the policy), with doubled disruptions
(service must fall), for convergence as the number of runs grows, and against the true lead times and
demand. The pytest suite runs these checks.
""")

    # ===== Bayesian network =====
    edges = "\n".join(f"- {net.BN_LABELS[a]} → {net.BN_LABELS[b]}" for a, b in net.BN_EDGES)
    states = "; ".join(f"{net.BN_LABELS[v]}: {' / '.join(s)}" for v, s in net.BN_STATES.items())
    add("bn", "structure", "Bayesian network structure", "method", f"""
The Product X Bayesian network (pgmpy) links each supplier's risk drivers to the events they cause, then to a
late delivery, then to a material shortage. The links come from domain knowledge; the probabilities are
learned from {len(sw):,} supplier-weeks. Edges:

{edges}

Variable states: {states}. Dual sourcing and visibility are mitigations that weaken the later links.
""")
    add("bn", "fitting", "How the Bayesian network is fitted", "method", f"""
In the Product X Bayesian network, supply disruption and quality failure are noisy-OR nodes: each driver state
has its own weekly trigger probability plus a leak, which needs one number per driver state instead of one
per combination, so rare combinations are still estimated well. The trigger probabilities are fitted by
maximum likelihood over the supplier-weeks, $\\hat q = \\arg\\max \\sum_w [y_w \\log p_w + (1 - y_w) \\log(1 - p_w)]$,
on the logit scale with scipy's L-BFGS-B. The other nodes use full conditional probability tables with a
BDeu prior (equivalent sample size 5). Queries use exact variable elimination: forward (what-if, set evidence
and read the outcome probabilities) and backward (diagnosis, observe an outcome and see which causes become
more likely).
""")
    tr = F.triggers
    trig_rows = [[r["event"], r["driver"], pct(r["p_trigger_per_week"], 1), pct(r["true_p_trigger"], 1)]
                 for _, r in tr.iterrows()]
    add("bn", "learned_triggers", "Learned vs. true trigger probabilities", "validation", f"""
Weekly trigger probabilities of the Product X Bayesian network's noisy-OR nodes, learned from the history,
next to the true values from the ground truth:

{table(["Event", "Driver", "Learned", "True"], trig_rows)}
""")
    sens_rows = [[r["driver"], f"{r['low_state']} → {r['high_state']}", pct(r["p_low"], 1), pct(r["p_high"], 1),
                  f"{r['swing'] * 100:.1f} pts"] for _, r in F.sens.iterrows()]
    sq = F.sens_q.iloc[0]
    add("bn", "drivers", "Which drivers matter most (tornado sensitivity)", "result", f"""
Tornado sensitivity of the weekly chance that a disruption starts at a Product X supplier: each driver is
moved from its best to its worst state with every other driver averaged over its usual distribution
(baseline {pct(F.sens['p_base'].iloc[0], 1)} a week):

{table(["Driver", "States", "P(disruption) best", "P(disruption) worst", "Swing"], sens_rows)}

{F.sens.iloc[0]['driver']} moves the weekly disruption chance the most, followed by
{F.sens.iloc[1]['driver'].lower()}. Regulatory risk has a small effect on disruptions and acts mainly through
rejected lots; for quality failure the strongest driver is {sq['driver'].lower()}
({pct(sq['p_low'], 1)} → {pct(sq['p_high'], 1)}).
""")
    dg = F.diag.head(8)
    diag_rows = [[r["driver"], pct(r["prior"], 1), pct(r["posterior"], 1), f"{r['lift']:.2f}×"] for _, r in dg.iterrows()]
    root = F.diag[F.diag["variable"].isin(bn.RISK_DRIVERS)].iloc[0]
    add("bn", "diagnosis", "Diagnosis: what is behind a shortage", "result", f"""
Backward reasoning in the Product X Bayesian network: given that a downstream stockout happened, how much
more likely each driver or event becomes (lift = P(state | stockout) ÷ P(state)):

{table(["State", "Usual probability", "Given a stockout", "Lift"], diag_rows)}

Among the risk drivers, {root['driver'].lower()} is the most over-represented when a stockout is observed
({pct(root['prior'], 1)} of weeks normally, {pct(root['posterior'], 1)} given the outcome,
{root['lift']:.1f}×). Mitigations have a lift below 1: they are less common in shortage weeks because they
prevent them.
""")
    h = F.handoff
    ho_rows = [[s, h.loc[s, "geopolitical_risk"], h.loc[s, "regulatory_risk"], h.loc[s, "financial_stress"],
                h.loc[s, "quality_audit"], pct(h.loc[s, "p_disruption_wk_avg"], 1), pct(h.loc[s, "p_disruption_year"]),
                pct(h.loc[s, "p_quality_failure_avg"], 1)] for s in top.index]
    add("bn", "forecast", "52-week disruption forecast per supplier (the hand-off)", "result", f"""
The Product X Bayesian network turns each supplier's current risk picture into a weekly disruption
probability for the 52 weeks from {net.HORIZON_START}: the hand-off to the Monte Carlo. Geopolitical,
regulatory, financial, audit and utilization states follow Markov chains fitted to each supplier's own
history, so an unusual state drifts back toward normal; natural hazards follow the share of hazard weeks in
each calendar month. The yearly figure is $1 - \\prod_t (1 - p_t)$.

{table(["Supplier", "Geopolitical now", "Regulatory now", "Financial stress now", "Last audit", "Avg weekly P(disruption)", "P(≥1 disruption in 52 weeks)", "Avg P(lot rejected)"], ho_rows)}

SUP_INT is the most likely to be disrupted ({pct(top['SUP_INT'])}). The pessimistic scenario on the page
holds every driver at its worst state all year for the chosen suppliers; for SUP_INT alone that gives
{pct(F.pess_sup_int)}.
""")
    well = F.cmp[F.cmp["n_rows"] >= 100]
    cal_rows = [[str(r["bin"]), pct(r["predicted"], 1), pct(r["observed"], 1), int(r["n"]), int(r["events"])]
                for _, r in F.calib.iterrows()]
    sc = F.scores
    add("bn", "validation", "Bayesian network validation", "validation", f"""
Validation of the Product X Bayesian network against the ground truth and a held-out year. The learned
conditional probabilities differ from the true values by {F.cmp['abs_error'].mean():.3f} on average over
{len(F.cmp)} entries; where the data is plentiful (at least 100 training rows) the largest error is
{pct(well['abs_error'].max(), 1)}. On the held-out last {bn.HOLDOUT_WEEKS} weeks (refitted without them),
the Brier score of the weekly disruption forecasts is {sc['brier']:.4f} against {sc['brier_base_rate']:.4f}
for always forecasting the training base rate, a skill score of {sc['skill']:+.1%}, on only
{sc['events']} disruptions in {sc['n']} supplier-weeks, so the held-out check is noisy. Calibration (forecast
vs. observed rate by forecast bin):

{table(["Forecast bin", "Mean forecast", "Observed rate", "Supplier-weeks", "Events"], cal_rows)}
""")
    add("bn", "how_to", "How to use the Bayesian network page", "how-to", """
On the Bayesian network page of the Product X dashboard:

- **What if:** set any of the eight root drivers (geopolitical risk, natural hazard, regulatory risk,
  financial stress, quality audit, capacity utilization, dual sourced, visibility) to a state, or leave it
  "unknown" so the network averages over it; the graph highlights the evidence and the cards show
  P(disruption), P(quality failure), P(late or short delivery) and P(stockout) with their change.
- **Drivers:** the learned trigger table and a tornado chart of each driver's swing.
- **Backward reasoning:** choose the observed outcome (stockout or late/short delivery) to see the lift of
  every driver.
- **Forecast:** the 52-week table per supplier; the "Pessimistic for" pills choose which suppliers have every
  driver held at its worst state.
- **Validation:** learned vs. true CPTs, holdout Brier score, skill and calibration.
""")

    # ===== Monte Carlo =====
    d = F.inputs.demand
    durs = F.inputs.durations
    add("mc", "design", "Monte Carlo simulation design and assumptions", "assumption", f"""
The Product X Monte Carlo simulation (numpy, vectorized over runs) plays the network forward one week at a
time for 52 weeks, {MC_RUNS:,} times per scenario, with common random numbers: every random draw is made
every week whether used or not, so scenarios see the same draws and their differences come from the
mitigation, not noise. Each week:

1. Arrivals land in each buffer.
2. A supplier that is up starts a disruption with the Bayesian network's probability for that supplier and
   week; its length is lognormal by cause, fitted from the {durs['n_events']} historical episodes (sigma
   {durs['sigma']:.2f} on the log scale); suppliers in the visibility program recover in
   {pct(durs['vis_mult'])} of the time.
3. Patients waiting from last week are served first, then this week's demand; of the unmet demand
   {pct(mc.BACKORDER_SHARE)} waits one week (a backorder) and the rest is lost.
4. Sites produce up to an order-up-to level (lead time + review period + safety stock), limited by capacity
   and inputs on hand.
5. Suppliers ship; each shipment's lead time is lognormal per lane and it is rejected in full with the
   network's lot-rejection probability. For a dual-sourced material, when one source goes down the other ships
   extra only after {mc.BACKUP_START_WK} weeks and ramps to its spare capacity over {mc.BACKUP_RAMP_WK} more weeks.

Demand follows a log-linear trend and yearly cycle fitted to history (weekly noise sigma {d['sigma']:.3f} on
the log scale, spikes of {d['spike_mult']:.2f}× in {pct(d['spike_p'], 1)} of weeks). Lost packs are worth
${net.PACK_PRICE_USD:,} each and {net.PATIENT_WEEKS_PER_PACK} patient-weeks of therapy. Finished-goods safety
stock is 4 weeks today. SUP_EXC and SUP_PKG are dual sourced in the history (their disruptions rarely make
deliveries late), but their second sources are not nodes in the network, so in the simulation they ship 100%
of their material and a disruption there is a full loss of that input (a conservative simplification).
Not modelled: transport-lane and port disruptions, random site outages, allocation
between distribution centers, and the cost of qualifying the backup supplier.
""")
    add("mc", "baseline", "Supply at risk with today's network (baseline)", "result", f"""
Monte Carlo results for the Product X baseline (today's network, {MC_RUNS:,} simulated years starting
{net.HORIZON_START}):

- Expected fill rate (share of demand served from stock in the week it arises): {pct(base['fill_rate_mean'], 1)}
  (standard error {pct(base['fill_rate_se'], 2)}); 5th percentile {pct(base['fill_rate_p5'], 1)}.
- P(at least one stockout week): {pct(base['p_any_stockout'])}; expected stockout weeks {base['stockout_weeks_mean']:.1f}.
- Expected patient-weeks of therapy lost: {base['patient_weeks_lost_mean']:,.0f}.
- Expected lost sales {money(base['revenue_at_risk_mean'])}; 95% value at risk (VaR: lost sales exceed this in
  1 year out of 20) {money(base['revenue_at_risk_var95'])}; 95% CVaR (average of the worst 5% of years)
  {money(base['revenue_at_risk_cvar95'])}.
- Average inventory value held: {money(base['inventory_value_mean'])}.
""")
    mit_rows = [[name, pct(r["fill_rate_mean"], 1), pct(r["p_any_stockout"]), f"{r['patient_weeks_lost_mean']:,.0f}",
                 money(r["revenue_at_risk_mean"]), money(r["revenue_at_risk_cvar95"]), money(r["inventory_value_mean"])]
                for name, r in mcs.iterrows()]
    sweep_rows = [[int(r["safety_stock_wk"]), pct(r["fill_rate_mean"], 1), pct(r["p_any_stockout"]),
                   money(r["revenue_at_risk_mean"]), money(r["inventory_value_mean"])] for _, r in F.sweep.iterrows()]
    add("mc", "mitigations", "Which mitigation helps most (scenario comparison)", "result", f"""
Product X mitigation scenarios compared on the same {MC_RUNS:,} simulated years:

{table(["Scenario", "Fill rate", "P(any stockout)", "Patient-weeks lost", "Expected lost sales", "CVaR 95%", "Inventory value"], mit_rows)}

{F.best} cuts expected lost sales the most, from {money(base['revenue_at_risk_mean'])} to
{money(best_row['revenue_at_risk_mean'])} a year. Safety-stock sweep (weeks of finished goods held;
{2000:,} runs each):

{table(["Safety stock (weeks)", "Fill rate", "P(any stockout)", "Expected lost sales", "Inventory value"], sweep_rows)}

{f"Safety stock alone needs {F.sweep_match} weeks to match dual sourcing." if F.sweep_match else "Even 8 weeks of safety stock does not match dual sourcing's lost sales."}
""")
    st_, sd2 = F.stress, F.stress_dual
    add("mc", "stress_test", "Outage stress test at SUP_INT", "result", f"""
Stress test of the Product X network: SUP_INT (key intermediate, Shanghai) is forced down for
{mc.STRESS_WEEKS} weeks from week {mc.STRESS_START_WK + 1}, on top of normal random risk, and every run is
compared with the same run without the forced outage, so the difference is the damage the outage causes.
On today's network the outage causes a shortage in {pct(st_['p_shortage'])} of simulated years; when it does,
the first extra shortage comes a median {st_['time_to_impact_wk']:.0f} weeks after the outage starts (the
inventory between Shanghai and the patients absorbs it for that long) and the last {st_['time_to_recover_wk']:.0f}
weeks after. The outage adds {money(st_['extra_revenue_lost_mean'])} of expected lost sales. With the
intermediate dual sourced, the same outage causes a shortage in {pct(sd2['p_shortage'])} of years and adds
{money(sd2['extra_revenue_lost_mean'])}. On the Monte Carlo page the supplier, outage length (2–20 weeks) and
network (baseline or dual-source) can be changed.
""")
    check_rows = [["pass" if r["passed"] else "FAIL", r["check"], r["result"], r["expected"]] for _, r in F.checks.iterrows()]
    add("mc", "validation", "Monte Carlo validation checks", "validation", f"""
Validation checks of the Product X Monte Carlo simulation ({int(F.checks['passed'].sum())} of
{len(F.checks)} pass):

{table(["Status", "Check", "Result", "Expected"], check_rows)}
""")
    add("mc", "how_to", "How to use the Monte Carlo page", "how-to", """
On the Monte Carlo page of the Product X dashboard:

- **Risk assumptions:** the "Hold geopolitical risk at high all year for" pills shock chosen suppliers (the
  Bayesian network recomputes their disruption probabilities and every scenario reruns); "Runs per scenario"
  switches between 1,000 and 5,000 simulated years.
- **Mitigation:** exceedance curves of lost sales per scenario and the trade-off between risk reduced and
  inventory held, including the safety-stock sweep.
- **Stress test:** choose the supplier, outage length and network to see time to impact and recovery.
- **Inside one scenario:** weeks of cover, weekly fill rate, and which supplier drives the stockouts.
- **Validation:** the checks table and the method and assumptions.
""")

    # ===== Scenario simulator =====
    threat_rows = []
    for r in F.threats:
        t = r["threat"]
        what = ([f"{net.BN_LABELS[dv]} {st} at {s}" for s, dv, st in t.overrides][:3]
                + [f"{n} down weeks {a + 1}–{a + w}" for n, a, w in t.outages])
        if len(t.overrides) > 3:
            what = [f"every driver at its worst state at all {n_sup} suppliers"]
        threat_rows.append([t.name, "; ".join(what) or "no shock"])
    add("simulator", "threats", "Preselected threats in the scenario simulator", "method", f"""
The Product X scenario simulator offers {len(sim.THREATS)} preselected threats. A threat holds Bayesian
network drivers at a state for the whole year (raising the weekly disruption probabilities in the hand-off),
forces outages on top of normal random risk, or both:

{table(["Threat", "What it does"], threat_rows)}

""" + "\n".join(f"- **{t.name}:** {t.description}" for t in sim.THREATS))
    mit_text = "\n".join(f"- **{m.name}:** {m.description}" for m in sim.MITIGATIONS.values())
    add("simulator", "recommendation_rule", "How the simulator recommends a mitigation", "method", f"""
The Product X scenario simulator recommends the mitigation that, added to the current plan, lowers the
expected cost of the year the most, where expected cost = expected revenue lost to shortages +
{pct(sim.HOLDING_COST_RATE)} a year of the average inventory value (capital, storage and expiry). A
recommendation is shown only if it saves at least {money(sim.MIN_GAIN_USD)} and {pct(sim.MIN_GAIN_SHARE)} of the
current expected cost; after that the simulator says "No further mitigation recommended". Mitigations stack
(a greedy search), each plan runs {sim.SIM_RUNS:,} simulated years with the same seed, and the three options are:

{mit_text}

Not priced: a premium for the backup's material, the one-off cost of qualifying it, and the cost of the
visibility program; treat a recommendation as "worth costing", not as a final business case.
""")
    rec_rows = [[r["threat"].name, " → ".join(r["path"]) or "none",
                 f"{pct(r['before']['p_any_stockout'])} → {pct(r['after']['p_any_stockout'])}",
                 f"{money(r['before']['revenue_at_risk_mean'])} → {money(r['after']['revenue_at_risk_mean'])}",
                 f"{r['before']['patient_weeks_lost_mean']:,.0f} → {r['after']['patient_weeks_lost_mean']:,.0f}"]
                for r in F.threats]
    not_first = [r for r in F.threats if r["path"] and r["path"][0] != lead]
    add("simulator", "results", "Recommended mitigations for every preselected threat", "result", f"""
Recommended mitigation sequence for each Product X preselected threat (no mitigation → after the sequence,
{sim.SIM_RUNS:,} simulated years per plan):

{table(["Threat", "Recommended mitigations", "P(any stockout)", "Expected lost sales", "Patient-weeks lost"], rec_rows)}

{lead} is the first recommendation in {first_steps.count(lead)} of {len(F.threats)} threats.
""" + (f"The exceptions ({', '.join(r['threat'].name for r in not_first)}) call for "
       f"{', '.join(sorted({r['path'][0].lower() for r in not_first}))} first, because they hit suppliers other "
       "than the intermediate, which is all the backup covers." if not_first else ""))
    for r in F.threats:
        t, b, a = r["threat"], r["before"], r["after"]
        opts = r["options"]
        opt_rows = [[o["mitigation"], money(o["saving"]), pct(o["p_any_stockout"]), money(o["cvar95"])]
                    for _, o in opts.iterrows()]
        add("simulator", f"threat_{t.key}", f"Scenario: {t.name}", "result", f"""
Scenario simulator results for the Product X threat "{t.name}". {t.description}

With no mitigation: fill rate {pct(b['fill_rate_mean'], 1)}, P(any stockout) {pct(b['p_any_stockout'])},
{b['patient_weeks_lost_mean']:,.0f} patient-weeks lost, expected lost sales {money(b['revenue_at_risk_mean'])},
CVaR 95% {money(b['revenue_at_risk_cvar95'])}, expected cost {money(sim.expected_cost(b))}. The chance of a
stockout peaks in week {r['worst_week'] + 1} at {pct(r['worst_p'])}.

Each mitigation on its own (expected cost saved vs. no mitigation):

{table(["Mitigation", "Expected cost saved", "P(any stockout)", "CVaR 95%"], opt_rows)}

Recommended sequence: {" → ".join(r['path']) or "none"}. After it: fill rate {pct(a['fill_rate_mean'], 1)},
P(any stockout) {pct(a['p_any_stockout'])}, expected lost sales {money(a['revenue_at_risk_mean'])}, expected
cost {money(sim.expected_cost(a))}.
""")
    add("simulator", "how_to", "How to use the scenario simulator page", "how-to", f"""
The Product X scenario simulator page runs in three steps:

1. **Scenario:** choose *Preselected* (one of {len(sim.THREATS)} threats) or *Custom*. Custom has one tab per
   network step: each supplier tab sets the six risk drivers (geopolitical risk, natural hazard, regulatory
   risk, financial stress, quality audit, capacity utilization; "forecast" leaves a driver on its Markov
   chain) and can force an outage for a range of weeks; each manufacturing site tab can force an outage
   (sites have no Bayesian network drivers). "Load" copies a preselected threat into the controls and "Clear
   all" resets them. Mitigations are never set there: the simulator recommends them. A collapsed table shows
   the Bayesian network's P(at least one disruption) per supplier for the threat.
2. **Downstream effects:** a world map of the network, colored by the share of simulated years in which each
   node is in trouble that week (suppliers down; sites down or with an input buffer under one week of demand;
   distribution centers unable to serve all demand), from gray through amber to red. A week slider, a Play /
   Pause button that animates the year, and a "Worst week" button move through the 52 weeks; a chart shows the
   weekly P(stockout) with no mitigation and with the current plan.
3. **Decision:** six KPIs (fill rate, P(any stockout), patient-weeks lost, expected lost sales, CVaR 95%,
   expected cost) with changes vs. no mitigation, the recommended mitigation with an "Apply?" button, Undo and
   Reset, and a table comparing every remaining option (any option can be applied). Applying a mitigation
   updates the map, chart and numbers; dual sourcing shows the EU backup lane as in use.
""")

    # ===== Executive summary =====
    add("summary", "findings", "Executive summary of the findings", "result", f"""
Executive summary of the Product X supply risk analysis (forecast year from {net.HORIZON_START}):

1. **Who is most likely to be disrupted, and why?** SUP_INT ({pct(top['SUP_INT'])} chance of a disruption
   next year), then {top.index[1]} ({pct(top.iloc[1])}). The driver that moves the weekly disruption chance most
   is {F.sens.iloc[0]['driver'].lower()} ({pct(F.sens.iloc[0]['p_low'], 1)} → {pct(F.sens.iloc[0]['p_high'], 1)}),
   then {F.sens.iloc[1]['driver'].lower()}.
2. **How much supply is at risk?** Expected fill rate {pct(base['fill_rate_mean'], 1)}, a stockout in
   {pct(base['p_any_stockout'])} of years, expected lost sales {money(base['revenue_at_risk_mean'])}, VaR 95%
   {money(base['revenue_at_risk_var95'])}, CVaR 95% {money(base['revenue_at_risk_cvar95'])}.
3. **Which mitigation helps most?** {F.best}: expected lost sales {money(base['revenue_at_risk_mean'])} →
   {money(best_row['revenue_at_risk_mean'])} and P(any stockout) {pct(base['p_any_stockout'])} →
   {pct(best_row['p_any_stockout'])}.

Recommended action: qualify the EU backup (SUP_INT_B) for the intermediate and cost it against the expected
savings; add finished-goods safety stock where a threat falls outside the intermediate (the excipient failure
and the perfect storm).
""")

    # ===== Engineering =====
    add("engineering", "stack", "Technology stack and code structure", "engineering", """
The Product X dashboard is a Streamlit multipage app (`app.py` builds the navigation from `ui.PAGES`). Model
and data code lives in `risk/` with no Streamlit and is covered by pytest: `network.py` (constants),
`markov.py` (Markov chains), `data.py` (loads the CSVs and documents their columns), `external.py` (turns the
public-data caches into weekly driver states), `bayes_net.py` (pgmpy Bayesian network, noisy-OR fit, queries,
sensitivity, holdout, forecast and hand-off), `monte_carlo.py` (vectorized numpy simulation, scenarios,
sweep, stress test, validation) and `simulator.py` (threats, mitigations and the recommendation rule).
`app_data.py` caches data loading and model runs keyed on the data files' modification times. The network map
is a custom D3 SVG component (`st.components.v2`) with D3, topojson-client and the world outline vendored in
`assets/vendor/`, so it works offline. Charts use Altair. The chat assistant (`assistant/`, laid out by
`chat_ui.py`) answers questions on every page: BM25 retrieval over the sections of this technical reference,
then Claude (claude-sonnet-5-5, low effort, streaming) answers from the retrieved sections, passed as search
results with citations enabled, so every answer links to the sections it used. The assistant spends API credits, so it asks for a password
shared with the hiring team; the rest of the dashboard is open. Dependencies are in `requirements.txt`; the app runs
in an Anaconda environment with `streamlit run app.py`.
""")
    add("engineering", "reproducibility", "Reproducibility and testing", "engineering", f"""
The Product X project is reproducible end to end: the public-data caches are committed in `data/raw/`, the
generator is seeded ({net.SEED}), and the Monte Carlo uses seed 0 with common random numbers, so the same
inputs give the same numbers. The pytest suite checks the Markov chain utilities, the public-data parsing,
the Bayesian network fit against the ground truth, the Monte Carlo validation checks, the simulator's plans
and recommendation rule, and that the committed CSVs and this technical reference match what their
generators produce. Page takeaways are computed from the data, never hard-coded. This reference is rebuilt
with `python docs/reference/build_reference.py`.
""")
    add("engineering", "workflow", "How the project was built with Claude Code", "engineering", """
The Product X dashboard was built with Claude Code as the main development tool, in five steps shown on the
Workflow page: (1) research papers on pharmaceutical supply chain risk and the models used to quantify it;
(2) scaffold the Streamlit app from hand-drawn page sketches, with a `CLAUDE.md` file giving Claude Code the
project context (the role, the page structure, conventions and how to run the app); (3) build the five-year
dataset, with three real public data sources fetched once and cached; (4) add the Bayesian network and Monte
Carlo models in `risk/`, tested with pytest and validated against the ground truth; (5) summarize the findings
in an executive summary and a generated technical reference, which also grounds the dashboard's chat
assistant.
Claude Code was used to scaffold pipelines and models, generate tests, refactor and document code, with each
change reviewed and verified in the running app.
""")

    # ===== Bio =====
    projects = "\n".join(f"- **{p['name']}:** {p['summary']} ({p['url']})" for p in bio.PROJECTS)
    awards = "\n".join(f"- **{a['title']}:** {a['caption']}" for a in bio.AWARDS)
    stack = "\n".join(f"- {g}: {', '.join(items)}" for g, items in bio.TECH_STACK.items())
    hobbies = ", ".join(h[1].lower() for h in bio.HOBBIES)
    add("bio", "profile", f"About the author, {bio.NAME}", "bio", f"""
{bio.NAME} built the Product X supply risk dashboard. Education: {"; ".join(f"{d}, {w}" for d, w in bio.DEGREES)}.
{bio.SUMMARY} Links: {", ".join(f"{k} {v}" for k, v in bio.LINKS.items())}.
""")
    add("bio", "experience", f"{bio.NAME}: skills, awards and projects", "bio", f"""
Technical skills of {bio.NAME}, the author of the Product X dashboard:

{stack}

Awards:

{awards}

Projects:

{projects}

Hobbies and interests: {hobbies}.
""")

    # ===== Glossary =====
    terms = [
        ("Fill rate", "Share of patient demand served from stock in the week it arises."),
        ("Stockout week", "A week in which the distribution centers cannot serve all demand."),
        ("Patient-weeks lost", f"Packs never delivered × {net.PATIENT_WEEKS_PER_PACK} weeks of therapy per pack."),
        ("Backorder", f"Unmet demand whose patients wait a week ({pct(mc.BACKORDER_SHARE)} of unmet demand in the model); the rest is lost."),
        ("Value at risk (VaR 95%)", "The amount of lost sales exceeded in 1 simulated year out of 20."),
        ("Conditional value at risk (CVaR 95%)", "The average lost sales in the worst 5% of simulated years."),
        ("Expected cost (simulator)", f"Expected lost sales plus {pct(sim.HOLDING_COST_RATE)} a year of the inventory value held."),
        ("Bayesian network", "A graph of cause and effect with a conditional probability table on every node; it reasons forward (what if) and backward (diagnosis)."),
        ("Conditional probability table (CPT)", "The probability of each state of a node for every combination of its parents' states."),
        ("Noisy-OR", "A CPT where each cause independently triggers the event with its own probability, plus a background leak."),
        ("Leak probability", "The chance the event happens with no modelled driver active."),
        ("BDeu prior", "A Bayesian Dirichlet prior used to estimate full CPTs from counts; equivalent sample size 5 here."),
        ("Lift", "P(state | outcome) ÷ P(state): how much more common a state is when the outcome happened."),
        ("Tornado sensitivity", "The swing in P(disruption) as one driver moves from its best to its worst state."),
        ("Markov chain", "A sequence where next week's state depends only on this week's, through a transition matrix."),
        ("Stationary distribution", "The long-run share of time a Markov chain spends in each state."),
        ("Hand-off", "The weekly P(disruption) and P(lot rejected) per supplier that the Bayesian network passes to the Monte Carlo."),
        ("Monte Carlo simulation", "Playing the year forward many times with random draws to get the distribution of outcomes."),
        ("Common random numbers", "Using the same random draws for every scenario so differences come from the scenario, not noise."),
        ("Lognormal distribution", "A distribution whose logarithm is normal; used for disruption lengths and lead times (positive, right-skewed)."),
        ("Brier score", "Mean squared error of probability forecasts against 0/1 outcomes (lower is better)."),
        ("Brier skill score", "Improvement of the Brier score over a constant base-rate forecast (above 0 beats it)."),
        ("Dual sourcing", "Ordering a material from two qualified suppliers (here 30% from the EU backup SUP_INT_B)."),
        ("Safety stock", "Inventory held to absorb disruptions, in weeks of demand (4 weeks of finished goods today)."),
        ("Supplier visibility", "Suppliers share inventory and forecast data, so disruptions are found and worked around sooner."),
        ("Single source", "A material with only one qualified supplier in use (SUP_API_A and SUP_INT)."),
        ("API", "Active pharmaceutical ingredient."),
        ("GMP", "Good manufacturing practice; FDA Import Alert 66-40 lists firms that have not met drug GMPs."),
        ("GPR index", "Caldara & Iacoviello's geopolitical risk index, the share of news articles about geopolitical tensions."),
        ("GDACS", "Global Disaster Alert and Coordination System (UN and European Commission)."),
        ("On-time-in-full (OTIF)", "A shipment that arrived on time, in full and passed quality inspection."),
    ]
    add("glossary", "terms", "Glossary of terms", "glossary",
        "Terms used in the Product X dashboard:\n\n" + "\n".join(f"- **{t}:** {d}" for t, d in terms))

    # ===== Limitations =====
    add("limitations", "list", "Limitations of the analysis and next steps", "limitation", f"""
Limitations of the Product X supply risk analysis:

- **Synthetic outcomes:** disruptions, shipments and demand are simulated from the real drivers, so the
  numbers show the method, not a real network's exposure.
- **Costs not priced:** qualifying the backup supplier, its material premium and the visibility program.
- **Not modelled:** transport-lane and port disruptions (the history has none), random manufacturing-site
  outages (the simulator can force one), allocation between distribution centers, and correlated
  disruptions across suppliers beyond shared drivers.
- **Judgment parameters:** the GDACS hazard radii, the FDA count cutoffs, the backup's {mc.BACKUP_START_WK}-week
  start and {mc.BACKUP_RAMP_WK}-week ramp, the {pct(mc.BACKORDER_SHARE)} backorder share and the
  {pct(sim.HOLDING_COST_RATE)} carrying cost are assumptions.
- **Small holdout:** the held-out year has only {F.scores['events']} disruptions, so forecast skill
  ({F.scores['skill']:+.1%}) is measured with a lot of noise.
- **Regulatory driver scope:** FDA import alerts target foreign firms, so domestic GMP problems (warning
  letters) are not captured.

Next steps: backtest the forecast year against the 2026 public data already cached; build a business case
with Procurement for dual sourcing; move the pipeline onto shared data (e.g. Databricks) with scheduled
driver refreshes and alerts when a supplier's forecast crosses a threshold; and evaluate the chat assistant
on a set of questions with known answers.
""")

    # ===== Literature =====
    for paper in ui.PAPERS:
        key = paper["short"].split(",")[0].split(" (")[0].lower().replace(" ", "_").replace("&", "and").replace(".", "")
        add("literature", key, paper["short"], "literature",
            f"{paper['citation']} Link: {paper['url']}\n\nUse in the Product X project: {paper['takeaway']}")
    srcs = "\n".join(f"- **{name}:** {info['citation']}" for name, info in F.sources.items())
    add("literature", "data_sources", "Public data sources and citations", "literature", f"""
Public data used in the Product X project, cached in `data/raw/` (citations from `SOURCES.json`):

{srcs}
""")
    return S


# --- Rendering -------------------------------------------------------------------------------------
def render_markdown(sections: list[Section]) -> str:
    out = [
        f"# {net.PRODUCT} supply risk dashboard: technical reference",
        "",
        f"Generated by `docs/reference/build_reference.py` from the models and data (seed {net.SEED}; history "
        f"{net.START_DATE} for {net.N_WEEKS} weeks; forecast year from {net.HORIZON_START}). Do not edit by hand: "
        "rerun the script after regenerating the data. Each `###` section is self-contained and is one retrieval "
        "chunk for the dashboard's chat assistant.",
        "",
        "## Contents",
        "",
    ]
    out += [f"- {title}" for key, title, _, _ in GROUPS if any(s.group == key for s in sections)]
    for key, title, page, intro in GROUPS:
        group = [s for s in sections if s.group == key]
        if not group:
            continue
        out += ["", f"## {title}", "", f"*{intro}*" + (f" Page: `{page}`." if page else "")]
        for s in group:
            out += ["", f"### {s.title}", "", f"<!-- id: {s.id} · kind: {s.kind} -->", "", s.body]
    return "\n".join(out).rstrip() + "\n"


def render_chunks(sections: list[Section]) -> str:
    lines = []
    for s in sections:
        key, title, page, _ = GROUP[s.group]
        lines.append(json.dumps({
            "id": s.id,
            "page": page,
            "page_title": title,
            "title": s.title,
            "kind": s.kind,
            "context": f"{net.PRODUCT} supply risk dashboard > {title} > {s.title}",
            "text": s.body,
        }, ensure_ascii=False))
    return "\n".join(lines) + "\n"


def build() -> tuple[str, str]:
    sections = build_sections(Facts())
    return render_markdown(sections), render_chunks(sections)


def main() -> None:
    md, chunks = build()
    MD_FILE.write_text(md, encoding="utf-8", newline="\n")
    CHUNKS_FILE.write_text(chunks, encoding="utf-8", newline="\n")
    n = chunks.count("\n")
    print(f"Wrote {MD_FILE.relative_to(ROOT)} ({len(md.split()):,} words) and {CHUNKS_FILE.relative_to(ROOT)} ({n} chunks)")


if __name__ == "__main__":
    main()
