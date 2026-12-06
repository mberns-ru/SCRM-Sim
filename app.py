import streamlit as st

import chat_ui
import ui

st.set_page_config(page_title="Supply Chain Analysis", layout="wide")
st.logo("assets/logo.svg", icon_image="assets/logo_icon.svg", size="large")
ui.apply_style()

ICONS = {
    "pages/1_Personal_Bio.py": ":material/person:",
    "pages/3_Problem.py": ":material/help:",
    "pages/8_Data_Generation.py": ":material/science:",
    "pages/4_Data.py": ":material/database:",
    "pages/5_Approaches.py": ":material/model_training:",
    "pages/6_Bayesian_Network.py": ":material/hub:",
    "pages/7_Monte_Carlo.py": ":material/casino:",
    "pages/9_Simulator.py": ":material/play_circle:",
    "pages/2_Workflow.py": ":material/route:",
    "pages/10_Executive_Summary.py": ":material/summarize:",
}


def page(i: int) -> st.Page:
    path, title, _ = ui.PAGES[i]
    return st.Page(path, title=title, icon=ICONS[path], default=i == 0)


# Navigation follows ui.PAGES: the analysis (problem -> how the data was generated -> data analysis -> methods),
# the models and the simulator, the executive summary, then the presenter and the engineering workflow.
PAGES = [page(i) for i in range(len(ui.PAGES))]
current = st.navigation(
    {
        "Analysis": PAGES[0:4],
        "Models": PAGES[4:7],
        "Summary": PAGES[7:8],
        "About": PAGES[8:10],
    }
)
# The chat assistant, on every page: a sidebar button that opens it with the current page as context.
chat_ui.launcher(ui.PAGES[[p.url_path for p in PAGES].index(current.url_path)][0])
current.run()
