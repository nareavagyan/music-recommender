"""Interactive app using the validation-selected ranking method."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

from improve_ranker import Ranker,normal,file_sha256

ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('--data',type=Path,default=ROOT/'restart_data')
p.add_argument('--run',type=Path,default=ROOT/'hybrid_improvement_v1')
args=p.parse_args()
st.set_page_config(page_title='Discover music',page_icon='🎧')
st.set_option('client.toolbarMode','viewer')

@st.cache_resource(max_entries=1)
def load(prepared,run,version):
    torch.set_num_threads(4)
    run=Path(run)
    selected=json.loads((run/'selection.json').read_text())
    for name,digest in selected.get('input_hashes',{}).items():
        if file_sha256(Path(prepared)/name)!=digest:
            raise ValueError('Evaluation input changed: '+name)
    for name,digest in selected.get('code_hashes',{}).items():
        if file_sha256(Path(__file__).parent/name)!=digest:
            raise ValueError('Evaluated ranking code changed: '+name)
    with (run/'serving.pt').open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=selected['checkpoint_sha256']:
            raise ValueError('Exported model does not match the evaluated checkpoint.')
    ranker=Ranker(prepared,run/'serving.pt','cpu')
    if ranker.data.manifest['encoded_sha256']!=selected['data_sha256']:
        raise ValueError('Prepared data differs from the evaluated data.')
    return ranker,selected

st.title('Discover music')
if not (args.run/'selection.json').exists() or not (args.run/'serving.pt').exists():
    st.info('Finish the comparison and export cells in your notebook first.')
    st.stop()
version=((args.run/'selection.json').stat().st_mtime_ns,
         (args.run/'serving.pt').stat().st_mtime_ns)
ranker,selection=load(str(args.data),str(args.run),version)
policy=ranker.policy
st.session_state.setdefault('chosen',[])

def clear():
    st.session_state.pop('recommendations',None)
    st.session_state.pop('recommendation_seeds',None)

def add(item):
    if item not in st.session_state.chosen:
        st.session_state.chosen.append(item);clear()

def remove(item):
    st.session_state.chosen.remove(item);clear()

query=st.text_input('Search for a song or artist',type='search',live='300ms',
                    placeholder='Type an artist or song title')
q=normal(query or '')
if len(q)>=2:
    tokens=q.split()
    matches=[entry for entry in policy.entries if all(t in entry[3] for t in tokens)]
    matches.sort(key=lambda e:(0 if e[1]==q else 1 if e[1].startswith(q) else 2,
                               -ranker.data.popularity[e[0]],e[2]))
    if not matches:st.info('No matching named recording in this historical collection.')
    else:
        page=st.number_input('Results page',min_value=1,
            max_value=max(1,(len(matches)+19)//20),value=1,key='page_'+q)
        for item,*_ in matches[(page-1)*20:page*20]:
            a,t=policy.names[item]
            st.button(f'{a} — {t}',key=f'add_{item}',width='stretch',
                disabled=item in st.session_state.chosen,on_click=add,args=(item,))

chosen=st.session_state.chosen.copy()
st.subheader(f'Your favourites ({len(chosen)})')
if not chosen:st.write('Choose at least three songs above.')
for item in chosen:
    left,right=st.columns([6,1]);a,t=policy.names[item]
    left.write(f'{a} — {t}')
    right.button('Remove',key=f'remove_{item}',on_click=remove,args=(item,))
if st.button('Recommend ten songs',type='primary',disabled=len(chosen)<3):
    with st.spinner('Finding recommendations…'):
        st.session_state.recommendations=ranker.recommend(chosen,selection['neural_weight'])
        st.session_state.recommendation_seeds=chosen
if st.session_state.get('recommendation_seeds')==chosen and 'recommendations' in st.session_state:
    rows=st.session_state.recommendations
    st.subheader('Your recommendations')
    if rows:st.dataframe(pd.DataFrame(rows)[['rank','title','artist']],hide_index=True)
    if len(rows)<10:st.info('Fewer than ten named recordings satisfy the display rules.')
