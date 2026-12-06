"""Shared page layout: header, KPI row, labelled section panels and a data-sources footer.

Every analysis page follows the same pattern: header -> KPI row -> themed panels -> footer.
"""

import itertools
from contextlib import contextmanager

import streamlit as st

from risk import network as net

# How the two models fit together (Methods and Workflow pages), as a Mermaid flowchart.
MODEL_PIPELINE = """
flowchart LR
    data[("Five years of history<br/>supplier risk, events,<br/>shipments, demand")]
    bn["`Bayesian network
*why* disruptions happen`"]
    hand["Weekly disruption and<br/>lot-rejection probabilities<br/>per supplier, next 52 weeks"]
    mc["`Monte Carlo simulation
*how much* is at risk`"]
    dec["Mitigation decision<br/>dual source, safety stock,<br/>visibility"]
    data --> bn
    data -- "lead times, durations,<br/>demand, inventory policy" --> mc
    bn --> hand --> mc --> dec
"""
MODEL_PIPELINE_ALT = (
    "History feeds the Bayesian network, whose weekly disruption probabilities feed "
    "the Monte Carlo simulation, which compares mitigations to inform a decision"
)

PAPERS = [
    {
        "citation": (
            "Wang, M. & Jie, F. (2019). Managing supply chain uncertainty and risk "
            "in the pharmaceutical industry. *Health Services Management Research*."
        ),
        "short": "Wang & Jie (2019), Health Services Management Research",
        "takeaway": (
            "Splits pharma supply chain risk into internal (operations, financial, "
            "quality) and external (supply, demand, environmental) risk, and proposes "
            "visibility, agility and flexibility as the capabilities that reduce it."
        ),
        "url": "https://doi.org/10.1177/0951484819845305",
    },
    {
        "citation": (
            "Vishnu, C.R., Sridharan, R. & Ram Kumar, P.N. (2019). Supply chain risk "
            "management: models and methods. *Int. J. Management and Decision Making*, "
            "18(1), 31–75."
        ),
        "short": "Vishnu, Sridharan & Ram Kumar (2019), Int. J. Management and Decision Making",
        "takeaway": (
            "Reviews the risk management cycle (identify, assess, model, mitigate, "
            "monitor) and catalogs the methods used at each step, including Monte "
            "Carlo simulation, value at risk, Bayesian networks and early-warning models."
        ),
        "url": (
            "https://scholar.google.com/scholar?q="
            "%22Supply+chain+risk+management%3A+models+and+methods%22+Vishnu"
        ),
    },
    {
        "citation": (
            "Jaberidoost, M., Nikfar, S., Abdollahiasl, A. & Dinarvand, R. (2013). "
            "Pharmaceutical supply chain risks: a systematic review. *DARU Journal of "
            "Pharmaceutical Sciences*, 21, 69."
        ),
        "short": "Jaberidoost et al. (2013), DARU Journal of Pharmaceutical Sciences",
        "takeaway": (
            "Systematic review that groups pharmaceutical supply chain risks into categories "
            "such as supply, financial, political, regulatory, environmental and organizational "
            "risk; regulatory risk is among the most often cited."
        ),
        "url": "https://doi.org/10.1186/2008-2231-21-69",
    },
    {
        "citation": (
            "Lawrence, J.-M., Hossain, N.U.I., Jaradat, R. & Hamilton, M. (2020). Leveraging a "
            "Bayesian network approach to model and analyze supplier vulnerability to severe "
            "weather risk: a case study of the U.S. pharmaceutical supply chain following "
            "Hurricane Maria. *International Journal of Disaster Risk Reduction*, 49, 101607."
        ),
        "short": "Lawrence et al. (2020), Int. J. Disaster Risk Reduction",
        "takeaway": (
            "Builds a Bayesian network of supplier vulnerability to severe weather and uses "
            "forward (what-if) and backward (diagnostic) reasoning plus sensitivity analysis "
            "to find the drivers that matter most."
        ),
        "url": "https://doi.org/10.1016/j.ijdrr.2020.101607",
    },
    {
        "citation": (
            "Schmitt, A.J. & Singh, M. (2009). Quantifying supply chain disruption risk using "
            "Monte Carlo and discrete-event simulation. *Proceedings of the 2009 Winter "
            "Simulation Conference*, 1237–1248."
        ),
        "short": "Schmitt & Singh (2009), Winter Simulation Conference",
        "takeaway": (
            "Gives every node and lane a disruption frequency and duration, simulates the "
            "network with backup ramp-up and customer behaviour, and shows that disruption "
            "risk depends on the inventory on hand when it strikes."
        ),
        "url": "https://doi.org/10.1109/WSC.2009.5429561",
    },
]

# Fixed color per disruption cause, so a cause keeps its color on every page and every
# supplier, even when some causes are missing from a chart. The order matters: it is the stacking
# order, and the palette passes the colorblind checks for neighbours in this order (terracotta and
# ochre must not touch).
CAUSES = ["geopolitical", "natural hazard", "financial", "regulatory", "other"]
CAUSE_COLORS = ["#2B7BA8", "#D46A3C", "#7E66C6", "#C04F7E", "#B08A12"]

# Public data behind three risk drivers (geopolitical, natural hazard, regulatory), cited in the footer.
DATA_REFERENCES = [
    ("Caldara & Iacoviello (2022), Measuring Geopolitical Risk, AER 112(4)", "https://www.matteoiacoviello.com/gpr.htm"),
    ("GDACS, Global Disaster Alert and Coordination System", "https://www.gdacs.org"),
    ("FDA Import Alert 66-40 (drug GMPs)", "https://www.accessdata.fda.gov/cms_ia/importalert_189.html"),
]

DATA_SOURCES = {
    "data/raw/gpr_monthly.csv": "country geopolitical risk index, real data (Caldara & Iacoviello)",
    "data/raw/gdacs_events.csv": "Orange and Red disaster alerts, real data (GDACS)",
    "data/raw/fda_import_alert_66_40.csv": "firms FDA detains for drug GMP failures, real data (FDA)",
    "supplier_weekly.csv": "weekly risk drivers and outcomes per supplier",
    "disruption_events.csv": "disruption episodes with cause and duration",
    "shipments.csv": "every shipment with lead time and quality result",
    "demand_weekly.csv": "weekly demand per distribution center",
    "nodes.csv, lanes.csv": "the network and its planned lead times",
    "inventory_policy.csv": "safety stock and starting inventory",
}


# Pages in presentation order: (page file, title, one-line summary). app.py builds the
# navigation from this list and each page's "Next" link uses it, so the order lives in one place.
PAGES = [
    ("pages/3_Problem.py", "Problem", "Product X, its supply network and the questions to answer."),
    ("pages/8_Data_Generation.py", "Data generation", "How the data was made: public sources, Markov chains, the ground truth and the files."),
    ("pages/4_Data.py", "Data analysis", "Five years of history: disruptions, shipments and demand."),
    ("pages/5_Approaches.py", "Methods", "Bayesian network and Monte Carlo simulation, and how they are validated."),
    ("pages/6_Bayesian_Network.py", "Bayesian network", "Which suppliers are likely to be disrupted, and why."),
    ("pages/7_Monte_Carlo.py", "Monte Carlo", "How much supply is at risk, and which mitigation helps most."),
    ("pages/9_Simulator.py", "Scenario simulator", "Pick a threat, watch it spread week by week, and apply the recommended mitigation."),
    ("pages/10_Executive_Summary.py", "Executive summary", "The findings and recommendations on one page."),
    ("pages/1_Personal_Bio.py", "Bio", "Background, skills and projects."),
    ("pages/2_Workflow.py", "Workflow", "Research, tooling and the AI-assisted build process."),
]

# Card surfaces (background, icon color). "card" is the default white panel on the gray page;
# "muted" is a gray panel for cards nested inside a white one; "good" is the green callout.
SURFACES = {
    "card": ("#FFFFFF", "#1B3A2F"),
    "muted": ("#F3F2EE", "#1B3A2F"),
    "good": ("#E3F2E8", "#1F7A4D"),
}

# Custom CSS, kept to what the theme in .streamlit/config.toml cannot do: card backgrounds on
# keyed containers (Streamlit gives a container with key="surface-card-3" the class
# st-key-surface-card-3), and the sidebar navigation size.
_SURFACE_CSS = "\n".join(
    f"""
[class*="st-key-surface-{name}-"] {{
    background: {bg};
    border-radius: 1.25rem;
    padding: 1.25rem 1.4rem;
}}
[class*="st-key-surface-{name}-"] [data-testid="stIconMaterial"] {{
    color: {ink};
}}"""
    for name, (bg, ink) in SURFACES.items()
)
# Subpages sit indented under their parent in the sidebar, behind a thin guide line, with a slightly
# smaller label. Streamlit's navigation has no nesting, so this targets each subpage's link by its URL.
SUBPAGES: list[str] = []  # URL paths (the page file name without its number prefix)
_SUBPAGE_CSS = "\n".join(
    f"""
[data-testid="stSidebarNav"] a[data-testid="stSidebarNavLink"][href$="/{path}"] {{
    margin-left: 1.1rem;
    border-left: 2px solid rgba(29, 38, 34, 0.15);
    border-radius: 0 0.5rem 0.5rem 0;
}}
[data-testid="stSidebarNav"] a[data-testid="stSidebarNavLink"][href$="/{path}"] span {{
    font-size: 0.95rem;
}}"""
    for path in SUBPAGES
)
STYLE = f"""<style>
[data-testid="stSidebarNav"] a span {{
    font-size: 1.05rem;
}}
[data-testid="stNavSectionHeader"] {{
    font-size: 0.82rem;
    opacity: 0.6;
}}
{_SUBPAGE_CSS}
{_SURFACE_CSS}
[class*="st-key-surface-muted-"] {{
    border-radius: 1rem;
    padding: 1rem 1.1rem;
}}
</style>"""

_surface_count = itertools.count()


def apply_style() -> None:
    """Inject the CSS. Called at the top of every run from app.py, which also restarts the card
    numbering so each card keeps the same key from one run to the next."""
    global _surface_count
    _surface_count = itertools.count()
    st.html(STYLE)


def surface(kind: str = "card", name: str | None = None, **kwargs):
    """A container with a background from SURFACES. Pass a fixed `name` for cards inside a
    fragment, which reruns on its own."""
    return st.container(key=f"surface-{kind}-{name or next(_surface_count)}", **kwargs)


def card(name: str | None = None, **kwargs):
    """A white rounded panel."""
    return surface("card", name, **kwargs)


def _index(path: str) -> int:
    return next(i for i, entry in enumerate(PAGES) if entry[0] == path)


def page_header(title: str, subtitle: str | None = None) -> None:
    """The title and a one-paragraph subtitle."""
    st.title(title, anchor=False)
    if subtitle:
        st.markdown(subtitle)


def kpi_row(items) -> None:
    """A row of white metric cards. `items` are (label, value, help, icon) tuples; help and icon
    are optional."""
    with st.grid(len(items), gap="small"):
        for item in items:
            label, value, help_, icon = (*item, None, None)[:4]
            with card(height="stretch"):
                st.metric(label, value, help=help_, icon=icon)


def takeaway(text: str, title: str = "Key finding") -> None:
    """A green callout stating the result of the section above, so each page builds the argument."""
    with surface("good"):
        st.markdown(f":material/insights: **{title}**  \n{text}")


def equations(items, title: str = "The equations") -> None:
    """Display equations in an expander, closed by default so the page reads cleanly for
    non-technical partners. `items` are (latex, reading) pairs; the reading is a one-line
    plain-language caption under the equation (markdown, may use inline $...$)."""
    with st.expander(title, icon=":material/functions:", expanded=False):
        for latex, reading in items:
            st.latex(latex)
            if reading:
                st.caption(reading)


def up_next(page: str) -> None:
    """Links to the previous and next pages, with the next one's summary."""
    i = _index(page)
    st.space("small")
    prev_col, next_col = st.columns([1, 2], gap="medium", vertical_alignment="bottom")
    if i > 0:
        path, title, _ = PAGES[i - 1]
        with prev_col:
            st.page_link(path, label=f"Back: {title}", icon=":material/arrow_back:")
    if i + 1 < len(PAGES):
        path, title, summary = PAGES[i + 1]
        with next_col, card():
            st.page_link(path, label=f"Next: {title}", icon=":material/arrow_forward:")
            st.caption(summary)


@contextmanager
def section(label: str, title: str, icon: str | None = None, border: bool = True):
    """A white card (or plain block, border=False) with a short gray label above its title,
    e.g. 'Network' over 'The supply chain'."""
    with card() if border else st.container():
        st.caption(f"{icon} {label}" if icon else label)
        st.subheader(title, anchor=False)
        yield


def data_sources_footer() -> None:
    st.divider()
    sources, about, refs = st.columns(3, gap="large")
    with sources:
        st.markdown("**Data sources**")
        st.caption("  \n".join(f"`{name}`: {desc}" for name, desc in DATA_SOURCES.items()))
    with about:
        st.markdown("**About the data**")
        st.caption(
            f"{net.PRODUCT}, its suppliers and sites are fictional. Geopolitical risk, natural hazards "
            "and regulatory risk are real public data for each supplier's city or country; everything else was sampled from a known "
            f"ground-truth model (seed {net.SEED}) so every method can be checked against the true answer. "
            f"History covers {net.N_WEEKS} weeks from {net.START_DATE}; the forecast year "
            f"starts {net.HORIZON_START}."
        )
    with refs:
        st.markdown("**References**")
        links = [(p["short"], p["url"]) for p in PAPERS] + DATA_REFERENCES
        st.caption("  \n".join(f"[{label}]({url})" for label, url in links))
