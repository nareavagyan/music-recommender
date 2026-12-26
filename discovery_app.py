"""Inference-only interface for an exported, validated neural checkpoint."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sqlite3
from types import SimpleNamespace
import unicodedata

import numpy as np
import pandas as pd
import streamlit as st
import torch

from restart_network import load_network

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--data', type=Path, default=ROOT / 'restart_data')
parser.add_argument('--run', type=Path, default=ROOT / 'discovery_run_v1')
args = parser.parse_args()

st.set_page_config(page_title='Discover music', page_icon='🎧')
st.set_option('client.toolbarMode', 'viewer')


def normal(value):
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())


def usable(artist, title):
    a, t = normal(artist), normal(title)
    return not ('karaoke' in a or 'tribute' in a or 'karaoke' in t
                or 'in the style of' in t)


@st.cache_resource(max_entries=1)
def load(data_folder, run_folder, version):
    torch.set_num_threads(4)
    prepared, run = Path(data_folder), Path(run_folder)
    manifest = json.loads((prepared / 'manifest.json').read_text())
    model, saved = load_network(run / 'serving.pt', SimpleNamespace(manifest=manifest))
    step = int(saved['step'])
    del saved
    ids = json.loads((prepared / 'song_ids.json').read_text())
    if len(ids) != manifest['songs'] or model.config['songs'] != len(ids):
        raise ValueError('Model and song catalogue do not match.')
    positions = {song: i for i, song in enumerate(ids)}
    popularity = np.load(prepared / 'popularity.npy', mmap_mode='r')
    with sqlite3.connect(prepared / 'metadata.sqlite') as connection:
        names = {song: (artist, title) for song, artist, title in connection.execute(
            'SELECT song_id,artist,title FROM songs')
            if song in positions and artist and title}
    known_artists = {normal(artist) for artist, _ in names.values()}
    representatives = {}
    for song, (artist, title) in names.items():
        if not usable(artist, title):
            continue
        key = normal(artist), normal(title)
        previous = representatives.get(key)
        if previous is None or popularity[positions[song]] > popularity[positions[previous]]:
            representatives[key] = song
    entries = [(song, normal(names[song][0]), normal(names[song][1]),
                normal(' '.join(names[song]))) for song in representatives.values()]
    return model, step, ids, positions, names, entries, popularity, known_artists


st.title('Discover music')
if not (args.run / 'serving.pt').exists():
    st.info('Export the selected checkpoint from your notebook first.')
    st.stop()
version = (args.run / 'serving.pt').stat().st_mtime_ns
model, step, ids, positions, names, entries, popularity, known_artists = load(
    str(args.data), str(args.run), version)
st.caption(f'{len(ids):,} song IDs · {len(entries):,} searchable recordings · '
           f'neural checkpoint {step:,}')
st.session_state.setdefault('chosen_songs', [])


def clear_results():
    st.session_state.pop('results', None)
    st.session_state.pop('result_inputs', None)


def add(song):
    if song not in st.session_state.chosen_songs:
        st.session_state.chosen_songs.append(song)
        clear_results()


def remove(song):
    st.session_state.chosen_songs.remove(song)
    clear_results()


query = st.text_input('Search for a song or artist', key='song_query', type='search',
                      live='300ms', placeholder='Type an artist or song title')
q = normal(query or '')
if len(q) >= 2:
    tokens = q.split()
    matches = [entry for entry in entries if all(token in entry[3] for token in tokens)]
    matches.sort(key=lambda entry: (
        0 if entry[1] == q else 1 if entry[1].startswith(q) else 2,
        -popularity[positions[entry[0]]], entry[2]))
    if not matches:
        st.info('No matching named recording in this historical collection.')
    else:
        st.caption(f'{len(matches):,} matching recordings. Click one to add it.')
        page = st.number_input('Results page', min_value=1,
            max_value=max(1, (len(matches)+19)//20), value=1, key='page_'+q)
        for song, *_ in matches[(page-1)*20:page*20]:
            artist, title = names[song]
            st.button(f'{artist} — {title}', key='add_'+song, width='stretch',
                disabled=song in st.session_state.chosen_songs, on_click=add, args=(song,))

selected = st.session_state.chosen_songs.copy()
st.subheader(f'Your favourites ({len(selected)})')
if not selected:
    st.write('Search above and select at least three songs you like.')
for song in selected:
    left, right = st.columns([6, 1])
    left.write(f'{names[song][0]} — {names[song][1]}')
    right.button('Remove', key='remove_'+song, on_click=remove, args=(song,))

diverse = st.checkbox('Variety: at most two tracks per artist', value=True)


def artist_members(artist):
    parts = [part.strip() for part in re.split(
        r'\s+(?:/|&|vs\.?|featuring|feat\.?)\s+', artist, flags=re.I)]
    return set(parts) if len(parts) > 1 and all(p in known_artists for p in parts) else {artist}


if st.button('Recommend ten songs', type='primary', disabled=len(selected) < 3):
    with st.spinner('Finding recommendations…'):
        seeds = np.array([positions[song] for song in selected])
        profile = torch.zeros((1, len(ids)))
        profile[0, seeds] = 1.
        with torch.inference_mode():
            scores = model(profile)[0]
            scores[torch.as_tensor(seeds)] = -torch.inf
            # Full-catalogue ordering: no fixed candidate-pool cutoff.
            ranking = torch.argsort(scores, descending=True).tolist()
        seen = {(normal(names[song][0]), normal(names[song][1])) for song in selected}
        artist_counts = Counter()
        results = []
        for index in ranking:
            if not torch.isfinite(scores[index]):
                continue
            song = ids[index]
            if song not in names:
                continue
            artist, title = names[song]
            if not usable(artist, title):
                continue
            key = normal(artist), normal(title)
            members = artist_members(key[0])
            if key in seen or (diverse and any(artist_counts[p] >= 2 for p in members)):
                continue
            seen.add(key)
            artist_counts.update(members)
            results.append(dict(rank=len(results)+1, song_id=song, artist=artist, title=title))
            if len(results) == 10:
                break
        st.session_state.results = results
        st.session_state.result_inputs = (selected, diverse)

if ('results' in st.session_state
        and st.session_state.get('result_inputs') == (selected, diverse)):
    results = st.session_state.results
    st.subheader('Your recommendations')
    if results:
        st.dataframe(pd.DataFrame(results)[['rank', 'title', 'artist']], hide_index=True)
    if len(results) < 10:
        st.info('Fewer than ten named recordings satisfy the current display filters.')

st.caption('Historical listening data. Only reliably labelled recordings are displayed; '
           'the model scores the full song-ID catalogue. The variety setting changes '
           'the displayed ordering, not the trained weights.')
