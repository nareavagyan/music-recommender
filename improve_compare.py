"""Resumable validation-only selection of a full-catalogue hybrid ranker."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sqlite3
import time

import numpy as np
import torch

from restart_data import user_metrics
from restart_network import choose_device
from improve_ranker import Ranker,file_sha256

STOP=False
def stop(*_):
    global STOP
    STOP=True

def write_json(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    os.replace(tmp,path)

def method(weight):
    return 'Neural' if weight==1 else 'Co-listening' if weight==0 else f'Hybrid: {int(weight*100)}% neural'

def summarize(con,phase):
    rows=con.execute('SELECT weight,COUNT(*),AVG(recall),AVG(precision),AVG(ndcg),AVG(shown) '
                     'FROM metrics WHERE phase=? GROUP BY weight',(phase,)).fetchall()
    return [dict(method=method(w),neural_weight=w,users=n,recall_at_10=r,
                 precision_at_10=p,ndcg_at_10=d,mean_tracks_shown=s)
            for w,n,r,p,d,s in rows]

def context_for(ranker,user):
    items=ranker.data.get(int(user))
    valid=items[ranker.policy.valid[items]]
    # Unique named recordings, exactly as selected in the website search.
    distinct=[];seen=set()
    for item in valid:
        key=ranker.policy.keys[int(item)]
        if key not in seen:
            seen.add(key);distinct.append(int(item))
    if len(distinct)<5:
        return None
    return np.random.default_rng(90421+int(user)).choice(distinct,5,replace=False)

def make_cohorts(ranker,tune_count,confirm_count):
    data=ranker.data
    eligible=np.flatnonzero((np.diff(data.indptr['validation'])>0)&
                            (np.diff(data.indptr['train'])>=5))
    # Exclude the previously viewed 5,000-user cohort from fresh confirmation.
    previous=np.random.default_rng(20261211).choice(eligible,min(5000,len(eligible)),replace=False)
    old_tuning=np.random.default_rng(572).choice(eligible,min(1000,len(eligible)),replace=False)
    order=np.random.default_rng(140572).permutation(eligible)
    tune=[]
    for user in order:
        if context_for(ranker,user) is not None:
            tune.append(int(user))
            if len(tune)==tune_count:break
    excluded=set(previous.tolist())|set(old_tuning.tolist())|set(tune)
    confirm=[]
    for user in order:
        if int(user) not in excluded and context_for(ranker,user) is not None:
            confirm.append(int(user))
            if len(confirm)==confirm_count:break
    if len(tune)!=tune_count or len(confirm)!=confirm_count:
        raise ValueError('Insufficient eligible users for requested disjoint cohorts.')
    return np.array(tune,dtype=np.int64),np.array(confirm,dtype=np.int64)

def evaluate(ranker,con,phase,users,weights,run,batch_size,started):
    completed={int(r[0]) for r in con.execute(
        'SELECT user FROM metrics WHERE phase=? GROUP BY user HAVING COUNT(*)=?',
        (phase,len(weights)))}
    pending=[int(u) for u in users if int(u) not in completed]
    for start in range(0,len(pending),batch_size):
        if STOP:return False
        batch=pending[start:start+batch_size]
        contexts=[context_for(ranker,u) for u in batch]
        neural=ranker.neural_scores(contexts)
        with con:
            for row,user in enumerate(batch):
                known=ranker.data.get(user)
                rankings=ranker.rankings(contexts[row],known,neural[row],weights)
                relevant=ranker.data.get(user,'validation')
                for weight,ranking in rankings.items():
                    m=user_metrics(ranking,relevant)
                    con.execute('INSERT OR REPLACE INTO metrics VALUES (?,?,?,?,?,?,?)',
                        (phase,user,float(weight),m['recall_at_10'],m['precision_at_10'],
                         m['ndcg_at_10'],len(ranking)))
        done=len(completed)+min(start+len(batch),len(pending))
        write_json(run/'progress.json',dict(state='running',phase=phase,pid=os.getpid(),
            users_done=done,users_total=len(users),elapsed_minutes=(time.monotonic()-started)/60,
            checkpoint_step=ranker.step))
        if start==0 or done//100!=(done-len(batch))//100 or done==len(users):
            print(f'{phase}: {done:,}/{len(users):,} users',flush=True)
            write_json(run/(phase+'_results.json'),summarize(con,phase))
    return True

def main(args):
    args.run.mkdir(parents=True,exist_ok=True)
    if (args.run/'selection.json').exists():
        print('Experiment already complete:',(args.run/'selection.json').read_text(),flush=True)
        return
    torch.set_num_threads(4)
    if (args.checkpoint.parent/'progress.json').exists():
        s=json.loads((args.checkpoint.parent/'progress.json').read_text())
        if s.get('state') in ['running','validating']:
            raise RuntimeError('Wait until neural training has stopped.')
    started=time.monotonic()
    write_json(args.run/'progress.json',dict(state='running',phase='loading',pid=os.getpid()))
    with args.checkpoint.open('rb') as f:
        checkpoint_hash=hashlib.file_digest(f,'sha256').hexdigest()
    settings=dict(checkpoint=str(args.checkpoint.resolve()),checkpoint_sha256=checkpoint_hash,
        tuning_users=args.tuning_users,confirmation_users=args.confirmation_users,
        policy='named, no karaoke/tribute, deduplicate artist/title, max two per resolved artist',
        context_songs=5,weights=[0.,.25,.5,.75,1.],fusion='full-catalogue reciprocal ranks; constant 60',
        validation_only=True,test_used=False,
        input_hashes={name:file_sha256(args.data/name) for name in
            ['metadata.sqlite','song_ids.json','popularity.npy']},
        code_hashes={name:file_sha256(Path(__file__).parent/name) for name in
            ['improve_ranker.py','restart_data.py','restart_network.py','restart_neighbours.py']})
    setting_path=args.run/'experiment.json'
    if setting_path.exists() and json.loads(setting_path.read_text())!=settings:
        raise ValueError('Experiment settings changed. Use a new run folder.')
    write_json(setting_path,settings)
    device=choose_device() if args.device=='auto' else torch.device(args.device)
    ranker=Ranker(args.data,args.checkpoint,device)
    print(f'Device: {device} | catalogue: {ranker.data.manifest["songs"]:,} songs | '
          f'training graph: {ranker.data.manifest["users"]:,} users | checkpoint {ranker.step:,}',flush=True)
    cohorts=args.run/'cohorts.npz'
    if cohorts.exists():
        saved=np.load(cohorts);tuning,confirmation=saved['tuning'],saved['confirmation']
    else:
        tuning,confirmation=make_cohorts(ranker,args.tuning_users,args.confirmation_users)
        np.savez(cohorts,tuning=tuning,confirmation=confirmation)
    assert not set(tuning)&set(confirmation)
    write_json(args.run/'dataset.json',dict(data_sha256=ranker.data.manifest['encoded_sha256'],
        users=ranker.data.manifest['users'],songs=ranker.data.manifest['songs'],
        checkpoint_step=ranker.step,all_training_interactions_used_for_co_listening=True))
    con=sqlite3.connect(args.run/'evaluation.sqlite')
    con.execute('CREATE TABLE IF NOT EXISTS metrics (phase TEXT,user INTEGER,weight REAL,'
        'recall REAL,precision REAL,ndcg REAL,shown INTEGER,PRIMARY KEY(phase,user,weight))')
    if not evaluate(ranker,con,'tuning',tuning,settings['weights'],args.run,args.batch_size,started):
        write_json(args.run/'progress.json',dict(state='stopped',reason='requested stop',resumable=True));return
    tuning_results=summarize(con,'tuning')
    winner=max(tuning_results,key=lambda r:r['ndcg_at_10'])
    neural=next(r for r in tuning_results if r['neural_weight']==1.)
    weight=winner['neural_weight'] if winner['ndcg_at_10']>neural['ndcg_at_10']+.0001 else 1.
    write_json(args.run/'locked_candidate.json',dict(neural_weight=weight,selected_using='tuning cohort only'))
    confirmation_weights=sorted(set([0.,weight,1.]))
    if not evaluate(ranker,con,'confirmation',confirmation,confirmation_weights,args.run,args.batch_size,started):
        write_json(args.run/'progress.json',dict(state='stopped',reason='requested stop',resumable=True));return
    confirmed=summarize(con,'confirmation')
    differences=np.array([r[0] for r in con.execute(
        'SELECT candidate.ndcg-neural.ndcg FROM metrics candidate JOIN metrics neural '
        'ON candidate.phase=neural.phase AND candidate.user=neural.user '
        'WHERE candidate.phase="confirmation" AND candidate.weight=? AND neural.weight=1. '
        'ORDER BY candidate.user',(weight,))])
    rng=np.random.default_rng(8721);means=[]
    for _ in range(20):
        samples=rng.integers(0,len(differences),size=(100,len(differences)))
        means.extend(differences[samples].mean(1).tolist())
    low,high=map(float,np.quantile(means,[.025,.975]))
    adopt=bool(weight!=1. and low>0 and differences.mean()>.0001)
    selected=weight if adopt else 1.
    selection=dict(neural_weight=selected,method=method(selected),checkpoint_step=ranker.step,
        checkpoint_sha256=checkpoint_hash,data_sha256=ranker.data.manifest['encoded_sha256'],
        tuning_candidate_weight=weight,adopted_candidate=adopt,
        paired_ndcg_difference=float(differences.mean()),paired_bootstrap_95_ci=[low,high],
        confirmation_results=confirmed,validation_only=True,test_used=False,
        policy=settings['policy'],context_songs=5,
        input_hashes=settings['input_hashes'],code_hashes=settings['code_hashes'])
    write_json(args.run/'selection.json',selection)
    write_json(args.run/'progress.json',dict(state='complete',phase='complete',
        users_done=len(tuning)+len(confirmation),users_total=len(tuning)+len(confirmation),
        selected_method=method(selected),checkpoint_step=ranker.step))
    print('COMPLETE:',json.dumps(selection,indent=2),flush=True)
    con.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--tuning-users',type=int,default=1000)
    p.add_argument('--confirmation-users',type=int,default=5000)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--device',choices=['auto','cpu','mps'],default='auto')
    args=p.parse_args()
    if min(args.tuning_users,args.confirmation_users,args.batch_size)<=0:p.error('Counts must be positive.')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:main(args)
    except Exception as error:
        args.run.mkdir(parents=True,exist_ok=True)
        write_json(args.run/'progress.json',dict(state='failed',error=str(error),resumable=True))
        raise
