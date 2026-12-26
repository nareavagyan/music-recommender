"""Interactive song recommendations. Start with: python3 -m streamlit run app.py"""

from pathlib import Path

import pandas as pd
import streamlit as st

from recommender import MusicRecommender


st.set_page_config(page_title="Find your next song", page_icon="🎧", layout="centered")
# Keep the theme menu while hiding development controls such as Deploy.
st.set_option("client.toolbarMode", "viewer")


@st.cache_resource
def load_recommender():
    # Resolve files beside this script, regardless of the terminal's current folder.
    return MusicRecommender(Path(__file__).resolve().parent)


st.title("Find your next song")
st.write("Choose a few favorites. Discover ten songs to try next.")

try:
    recommender = load_recommender()
except (FileNotFoundError, ValueError, RuntimeError, KeyError) as error:
    st.error(
        "The app could not load its music collection. Keep music_recommender.pt "
        "and song_metadata.json in the same folder as app.py and recommender.py."
    )
    with st.expander("Show the loading error"):
        st.code(str(error))
    st.stop()


def clear_results():
    st.session_state.pop("recommendations", None)
    st.session_state.pop("based_on", None)


def use_example():
    favorites = recommender.example_ids
    st.session_state["favorites"] = favorites
    st.session_state["recommendations"] = recommender.recommend(favorites)
    st.session_state["based_on"] = favorites.copy()


selected = st.multiselect(
    "Which songs do you like?",
    options=recommender.options,
    format_func=recommender.label,
    placeholder="Search for a song or artist…",
    help="Choose 3–10 songs from the collection. A few favorites are enough to start.",
    max_selections=10,
    key="favorites",
    on_change=clear_results,
)

primary, secondary = st.columns([3, 2])
with primary:
    recommend_clicked = st.button(
        "Recommend songs", type="primary", width="stretch", key="recommend"
    )
with secondary:
    st.button(
        "Try an example", on_click=use_example, width="stretch", key="example"
    )

if recommend_clicked:
    if len(selected) < 3:
        clear_results()
        st.warning("Choose at least three favorite songs to get recommendations.")
    else:
        st.session_state["recommendations"] = recommender.recommend(selected)
        st.session_state["based_on"] = selected.copy()

if "recommendations" in st.session_state:
    st.divider()
    st.subheader("Your recommendations")
    based_on = [
        recommender.label(song_id) for song_id in st.session_state["based_on"]
    ]
    st.caption("Based on: " + "; ".join(based_on))

    table = pd.DataFrame(st.session_state["recommendations"])
    table = table[["rank", "title", "artist"]].rename(
        columns={"rank": "Rank", "title": "Song", "artist": "Artist"}
    )
    st.dataframe(table, hide_index=True, width="stretch", height=390, row_height=32)

st.caption(
    "Search within our historical music collection. Newer releases may be missing."
)
