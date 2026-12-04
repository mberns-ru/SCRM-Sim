from pathlib import Path

import streamlit as st

import ui
from ui import PAPERS

ROOT = Path(__file__).parent.parent

ui.page_header(
    "Workflow",
    "How this dashboard was built, from background research to the final summary.",
)

# --- 1. Research --------------------------------------------------------------
with ui.card():
    st.subheader(":material/menu_book: 1. Research supply chain risk", anchor=False)
    st.markdown(
        "Read papers on supply chain risk in the pharmaceutical industry and the "
        "models used to quantify it."
    )
    with st.grid(3, gap="small"):
        for paper in PAPERS:
            with ui.surface("muted", height="stretch"):
                st.markdown(paper["citation"])
                st.caption(paper["takeaway"])
                st.link_button("Read paper", paper["url"], icon=":material/open_in_new:")

# --- 2. Setup -----------------------------------------------------------------
with ui.card():
    st.subheader(":material/terminal: 2. Set up the Streamlit dashboard", anchor=False)
    st.markdown(
        "Scaffolded the app with **Claude Code** in an **Anaconda** environment, "
        "starting from hand-drawn page sketches. A `CLAUDE.md` file gives Claude "
        "Code the project context: the role, the page structure and how to run the app."
    )
    md_col, sketch_col = st.columns(2, gap="large")

    with md_col:
        claude_md = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
        structure = claude_md[claude_md.index("## Structure") : claude_md.index("## Data")].strip()
        st.code(structure, language="markdown")
        st.caption("Excerpt from CLAUDE.md")

    with sketch_col:
        with st.grid(2, gap="small"):
            st.image(
                str(ROOT / "assets" / "sketch_personal_bio.png"),
                caption="Personal bio",
                alt="Hand-drawn wireframe of the personal bio page",
            )
            st.image(
                str(ROOT / "assets" / "sketch_workflow.png"),
                caption="Workflow",
                alt="Hand-drawn wireframe of the workflow page",
            )
        st.caption("Page sketches drawn before building")

# --- 3. Dataset ---------------------------------------------------------------
with ui.card():
    st.subheader(":material/database: 3. Add the dataset", anchor=False)
    st.markdown(
        "Built a five-year dataset for a fictional single-product network: weekly supplier risk "
        "monitoring, disruption events, shipments and demand. Three risk drivers are **real public "
        "data** joined on each supplier's city or country: geopolitical risk from the Caldara & "
        "Iacoviello GPR index, natural hazards from GDACS disaster alerts, and regulatory risk from "
        "FDA Import Alert 66-40 listings (with Internet Archive snapshots for firms since removed), "
        "downloaded once by "
        "`data/fetch_external.py` and cached in `data/raw/`. Everything downstream of the drivers "
        "is sampled from a known ground-truth model, so each method can be checked against the "
        "true answer."
    )
    st.page_link("pages/4_Data.py", label="Open the data page", icon=":material/table_view:")

# --- 4. Models ----------------------------------------------------------------
with ui.card():
    st.subheader(":material/model_training: 4. Add models", anchor=False)
    st.markdown(
        "A Bayesian network (pgmpy, noisy-OR tables fitted by maximum likelihood) explains why suppliers "
        "are disrupted and hands weekly probabilities to a vectorized Monte Carlo simulation (numpy) that "
        "measures how much supply is at risk. Both live in `risk/` without Streamlit, are covered by pytest "
        "and are checked against the ground truth."
    )
    with st.container(horizontal=True):
        st.page_link("pages/5_Approaches.py", label="Methods", icon=":material/model_training:")
        st.page_link("pages/6_Bayesian_Network.py", label="Bayesian network", icon=":material/hub:")
        st.page_link("pages/7_Monte_Carlo.py", label="Monte Carlo", icon=":material/casino:")

# --- 5. Summary ---------------------------------------------------------------
with ui.card():
    st.subheader(":material/summarize: 5. Summarize and document", anchor=False)
    st.markdown(
        "The executive summary puts the findings and recommendations on one page. A technical reference "
        "documents the data, methods, assumptions, validation and results section by section. "
        "`docs/reference/build_reference.py` generates it from the live models, so every number matches "
        "the pages, and a test fails when it goes stale. Each section is written to stand on its own, so it "
        "doubles as the knowledge base for a retrieval-grounded (RAG) chat assistant."
    )
    reference = ROOT / "docs" / "reference" / "technical_reference.md"
    with st.container(horizontal=True):
        st.page_link("pages/10_Executive_Summary.py", label="Executive summary", icon=":material/summarize:")
        if reference.exists():
            st.download_button("Download the technical reference", reference.read_bytes(),
                               file_name="Product_X_technical_reference.md", mime="text/markdown",
                               icon=":material/download:")

ui.up_next("pages/2_Workflow.py")
