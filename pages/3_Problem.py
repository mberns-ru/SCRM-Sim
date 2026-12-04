from pathlib import Path

import streamlit as st

import ui
from network_view import show_network
from risk import network as net

ROOT = Path(__file__).parent.parent

SUPPLIERS = [n for n in net.NODES if n[2] == "supplier"]
SITES = [n for n in net.NODES if n[2] == "manufacturing"]

# Key facts shown as chips under the scenario.
FACTS = [
    (":material/factory:", f"{len(SITES)} manufacturing steps"),
    (":material/local_shipping:", f"{sum(n[6] for n in SUPPLIERS)} suppliers + 1 qualified backup"),
    (":material/warning:", f"{sum(n[5] for n in SUPPLIERS)} single-source suppliers"),
    (":material/warehouse:", f"{len(net.DCS)} distribution centers"),
    (":material/medication:", f"~{net.DEMAND_BASE:,.0f} packs a week"),
    (":material/schedule:", f"1 pack = {net.PATIENT_WEEKS_PER_PACK} weeks of therapy"),
]

QUESTIONS = [
    {
        "icon": ":material/crisis_alert:",
        "title": "Who is most likely to be disrupted, and why?",
        "detail": "Rank suppliers by their chance of a disruption in the next 52 weeks, and show which risk "
        "drivers push it up.",
        "method": "Bayesian network",
    },
    {
        "icon": ":material/inventory_2:",
        "title": "How much supply is at risk?",
        "detail": "Service level, the chance of a stockout, patient-weeks of therapy lost, and revenue at risk "
        "in a typical and a bad year.",
        "method": "Monte Carlo simulation",
    },
    {
        "icon": ":material/shield:",
        "title": "Which mitigation helps most?",
        "detail": "Compare dual sourcing, extra safety stock and supplier visibility by how much risk each "
        "one removes.",
        "method": "Monte Carlo scenarios",
    },
]

ui.page_header("Problem")

# --- Scenario -----------------------------------------------------------------
with st.container():
    st.subheader(net.PRODUCT, anchor=False)
    bottle, text = st.columns([1, 7], vertical_alignment="center")
    with bottle:
        st.image(str(ROOT / "assets" / "product_x.svg"), width=96, alt=f"Pill bottle labelled {net.PRODUCT}")
    with text:
        st.markdown(
            f"**{net.PRODUCT}** is a fictional specialty drug. Suppliers ship starting materials to an API "
            "site in Ireland; the API is formulated and packaged in the US, then shipped to distribution "
            "centers in the US and EU. Two suppliers are the only source of their material, and one of them, "
            "the key intermediate supplier in China, has had elevated geopolitical risk in almost every month "
            "since 2021 on the Caldara & Iacoviello index. "
            "**A shortage means patients miss therapy.**"
        )
        with st.container(horizontal=True, gap="small"):
            for icon, fact in FACTS:
                st.badge(fact, icon=icon, color="gray")

# --- Supply chain ---------------------------------------------------------------
with ui.section("Network", "The supply chain", icon=":material/account_tree:"):
    show_network("problem_network_view", default="Graph")

ui.takeaway(
    "Every pack passes through one chain of three sites, and two suppliers have no second source in use. "
    "If the key intermediate supplier in China stops shipping, nothing replaces it until its EU backup "
    "is brought in, so supply depends on how much inventory sits downstream."
)

# --- Questions --------------------------------------------------------------------
st.subheader("Questions to answer for the next 52 weeks", anchor=False)
with st.grid(len(QUESTIONS), gap="small", min_column_width=240):
    for i, q in enumerate(QUESTIONS, 1):
        with ui.card(height="stretch"):
            st.markdown(f"#### {q['icon']} {i}. {q['title']}")
            st.markdown(q["detail"])
            st.badge(q["method"], icon=":material/model_training:", color="gray")

ui.up_next("pages/3_Problem.py")

ui.data_sources_footer()
