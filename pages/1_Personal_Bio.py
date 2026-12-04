from pathlib import Path

import streamlit as st

import ui
from bio_content import AWARDS, DEGREES, HOBBIES, LINKS, NAME, PROJECTS, SUMMARY, TECH_STACK

ASSETS = Path(__file__).parent.parent / "assets"

# --- Bio ---------------------------------------------------------------
ui.page_header("Bio")

with st.container(horizontal=True, vertical_alignment="center", gap="large"):
    st.image(str(ASSETS / "headshot.png"), width=180, alt=f"Headshot of {NAME}")
    with st.container():
        st.header(NAME, anchor=False)
        st.markdown("  \n".join(f"**{degree}**, {where}" for degree, where in DEGREES))
        st.markdown(SUMMARY)
        with st.container(horizontal=True):
            icons = {"LinkedIn": ":material/work:", "GitHub": ":material/code:", "Portfolio": ":material/language:"}
            for label, url in LINKS.items():
                st.link_button(label, url, icon=icons[label])

st.divider()

# --- Tech stack + hackathon ---------------------------------------------------
stack_col, *award_cols = st.columns([2, 1, 1], gap="medium")

with stack_col:
    st.subheader("Tech stack", anchor=False)
    for group, items in TECH_STACK.items():
        badges = " ".join(f":blue-badge[{item}]" for item in items)
        st.markdown(f"**{group}**  \n{badges}")

for col, award in zip(award_cols, AWARDS):
    with col, ui.card(height="stretch"):
        st.image(str(ASSETS / award["image"]), alt=award["alt"], width="stretch")
        st.markdown(f":material/emoji_events: **{award['title']}**")
        st.caption(award["caption"])

# --- Projects -----------------------------------------------------------------
st.subheader("Projects", anchor=False)

with st.grid(3, gap="medium"):
    for project in PROJECTS:
        with ui.card(height="stretch"):
            st.markdown(f"#### {project['icon']} {project['name']}")
            st.markdown(project["summary"])
            with st.container(horizontal=True):
                st.link_button("GitHub", project["url"], icon=":material/code:")
                if project["app"]:
                    st.link_button("Live app", project["app"], icon=":material/open_in_new:")

# --- Hobbies ------------------------------------------------------------------
st.subheader("Hobbies and interests", anchor=False)

with st.grid(3, gap="medium"):
    for filename, label, alt in HOBBIES:
        st.image(str(ASSETS / filename), caption=label, alt=alt, width="stretch")

ui.up_next("pages/1_Personal_Bio.py")
