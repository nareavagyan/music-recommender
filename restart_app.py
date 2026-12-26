"""Interactive preview with live search and explicit personal relevance ratings."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import unicodedata
import numpy as np
import pandas as pd
import streamlit as st
import torch
from restart_data import Histories
from restart_network import load_network, network_topk, fuse
from restart_neighbours import CoListening

ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('--data',type=Path,default=ROOT/'restart_data')
p.add_argument('--run',type=Path,default=ROOT/'restart_run')
args=p.parse_args()
st.set_page_config(page_title='Discover music',page_icon='🎧')
st.set_option('client.toolbarMode','viewer')

def normal(value):
    return ' '.join(unicodedata.normalize('NFKC',value).casefold().split())

@st.cache_resource(max_entries=1)
def load(data_folder,run_folder,version):
    torch.set_num_threads(4)
    data=Histories(data_folder)
    model,saved=load_network(Path(run_folder)/'serving.pt',data)
    step=saved['step']
    del saved
    with sqlite3.connect(Path(data_folder)/'metadata.sqlite') as con:
        names={song:(artist,title) for song,artist,title in con.execute('SELECT song_id,artist,title FROM songs')}
    ids=json.loads((Path(data_folder)/'song_ids.json').read_text())
    positions={song:i for i,song in enumerate(ids)}
    representatives={}
    for song,(artist,title) in names.items():
        key=(normal(artist),normal(title))
        if key not in representatives or data.popularity[positions[song]] > data.popularity[positions[representatives[key]]]:
            representatives[key]=song
    entries=[(song,normal(names[song][0]),normal(names[song][1]),normal(' '.join(names[song]))) for song in representatives.values()]
    selection=json.loads((Path(run_folder)/'selection.json').read_text())
    return data,model,CoListening(data),ids,positions,names,entries,selection,step

st.title('Discover music')
if not (args.run/'serving.pt').exists() or not (args.run/'selection.json').exists():
    st.info('Run the notebook’s validation and export cell before opening the app.')
    st.stop()
version=(args.run/'serving.pt').stat().st_mtime_ns
data,model,neighbours,ids,positions,names,entries,selection,step=load(str(args.data),str(args.run),version)
weight=selection['selected']['neural_weight']
method='Co-listening' if weight==0 else 'Neural autoencoder' if weight==1 else 'Combined model'
st.caption(f'{len(ids):,} song IDs · {len(entries):,} named recordings · {method}')
st.session_state.setdefault('chosen_songs',[])

def clear_results():
    for key in ['results','result_seeds','liked_results']:
        st.session_state.pop(key,None)

def add(song):
    if song not in st.session_state.chosen_songs and len(st.session_state.chosen_songs)<20:
        st.session_state.chosen_songs.append(song)
        clear_results()

def remove(song):
    st.session_state.chosen_songs.remove(song)
    clear_results()

query=st.text_input('Search for a song or artist',key='song_query',type='search',
                    live='300ms',placeholder='Type Coldplay to see songs below')
q=normal(query or '')
if len(q)>=2:
    tokens=q.split()
    matches=[entry for entry in entries if all(token in entry[3] for token in tokens)]
    matches.sort(key=lambda entry:(0 if entry[1]==q else 1 if entry[1].startswith(q) else 2,
                                   -data.popularity[positions[entry[0]]],entry[2]))
    if not matches:
        st.info('No matching named songs in this historical collection. Try a different spelling.')
    else:
        st.caption(f'{len(matches):,} matching songs. Click a song to add it.')
        page=st.number_input('Results page',min_value=1,max_value=max(1,(len(matches)+19)//20),value=1,key='search_page_'+q)
        for song,*_ in matches[(page-1)*20:page*20]:
            artist,title=names[song]
            st.button(f'{artist} — {title}',key='add_'+song,width='stretch',
                      disabled=song in st.session_state.chosen_songs or len(st.session_state.chosen_songs)>=20,
                      on_click=add,args=(song,))

selected=st.session_state.chosen_songs.copy()
st.subheader(f'Your favourites ({len(selected)})')
if not selected:
    st.write('Search above, then click three or more songs.')
for song in selected:
    a,b=st.columns([6,1])
    a.write(f'{names[song][0]} — {names[song][1]}')
    b.button('Remove',key='remove_'+song,on_click=remove,args=(song,))

if st.button('Recommend ten songs',type='primary',disabled=len(selected)<3):
    with st.spinner('Finding recommendations…'):
        seeds=np.array([positions[song] for song in selected])
        profile=torch.zeros((1,len(ids)))
        profile[0,seeds]=1.
        neural_ranking=network_topk(model,profile,[seeds],k=100)[0]
        neighbour_ranking=neighbours.recommend(seeds,seeds,100)
        ranking=fuse(neighbour_ranking,neural_ranking,weight,k=200)
        seen={(normal(names[song][0]),normal(names[song][1])) for song in selected}
        results=[]
        for index in ranking:
            song=ids[index]
            if song not in names: continue
            artist,title=names[song]
            key=(normal(artist),normal(title))
            if key in seen: continue
            seen.add(key)
            results.append(dict(rank=len(results)+1,song_id=song,artist=artist,title=title))
            if len(results)==10: break
        st.session_state.results=results
        st.session_state.result_seeds=selected

if 'results' in st.session_state and st.session_state.get('result_seeds')==selected:
    results=st.session_state.results
    st.subheader('Your recommendations')
    st.dataframe(pd.DataFrame(results)[['rank','title','artist']],hide_index=True)
    liked=st.multiselect('After listening, which songs do you actually like?',
          options=[r['song_id'] for r in results],key='liked_results',
          format_func=lambda song:f'{names[song][0]} — {names[song][1]}')
    if st.button('Save my rating'):
        record=dict(checkpoint_step=step,method=method,neural_weight=weight,seeds=selected,
                    recommended=results,liked=liked,liked_count=len(liked),shown=len(results),
                    personal_precision=len(liked)/max(1,len(results)))
        with (args.run/'personal_ratings.jsonl').open('a') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
        st.success(f'You rated {len(liked)} of {len(results)} recommendations as good for this selection.')
        st.caption('One selection does not establish accuracy for other people or inputs.')
st.caption('Historical music collection. Missing listening records are not explicit dislikes.')
