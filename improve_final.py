"""One frozen, resumable held-out test. Never selects or trains a method."""
import argparse
import csv
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import subprocess
import sys

import numpy as np
import torch

from improve_ranker import Ranker,file_sha256
from improve_compare import context_for
from restart_data import user_metrics
from restart_network import choose_device

PROJECT=RUN=RESERVED=None
STOP=False

def write(path,value):
    def native(v):
        if isinstance(v,np.generic):return v.item()
        raise TypeError(f'Unsupported JSON value: {type(v)}')
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False,default=native))
    tmp.replace(path)

def stop_signal(*_):
    global STOP
    STOP=True

def run_test(args):
    output=args.run/'final_test.json'
    if output.exists():
        print('Final test already saved. Showing existing results. No evaluation rerun.',flush=True)
        print(output.read_text());return
    selection_path=args.run/'selection.json'
    selected=json.loads(selection_path.read_text())
    if json.loads((args.run/'progress.json').read_text()).get('state')!='complete':
        raise RuntimeError('Finish method selection first.')
    for name,digest in selected['input_hashes'].items():
        if file_sha256(args.data/name)!=digest:raise ValueError('Data changed: '+name)
    for name,digest in selected['code_hashes'].items():
        if file_sha256(Path(__file__).parent/name)!=digest:raise ValueError('Scoring code changed: '+name)
    if file_sha256(args.run/'serving.pt')!=selected['checkpoint_sha256']:
        raise ValueError('The website model differs from the selected checkpoint.')
    reserved=np.load(args.reserved)
    if reserved.ndim!=1 or len(reserved)!=len(np.unique(reserved)) or not np.issubdtype(reserved.dtype,np.integer):
        raise ValueError('Invalid reserved test cohort.')
    frozen=args.run/'final_release';frozen.mkdir(exist_ok=True)
    protocol=dict(selection_sha256=file_sha256(selection_path),
        checkpoint_sha256=selected['checkpoint_sha256'],data_sha256=selected['data_sha256'],
        reserved_cohort_sha256=file_sha256(args.reserved),selected_weight=float(selected['neural_weight']),
        context_generator_sha256=hashlib.sha256(inspect.getsource(context_for).encode()).hexdigest(),
        input_hashes=selected['input_hashes'],code_hashes=selected['code_hashes'],
        context='five distinct named training songs; seed 90421+user index',
        candidates='full catalogue; exclude all training songs; validation songs are not provided',
        display_policy=selected['policy'],targets='reserved users held-out TEST songs only',
        skip_policy='exclude reserved users lacking five displayable training songs; no replacement users',
        purpose='final evaluation of a method fixed before test results; no reselection')
    path=frozen/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=protocol:
        raise ValueError('Frozen final-test protocol changed. Do not change the experiment after testing.')
    write(path,protocol)
    if (frozen/'model.pt').exists():
        if file_sha256(frozen/'model.pt')!=protocol['checkpoint_sha256']:
            raise ValueError('Frozen model file differs.')
    else:
        temp=frozen/'model.pt.tmp';shutil.copyfile(args.run/'serving.pt',temp)
        if file_sha256(temp)!=protocol['checkpoint_sha256']:raise ValueError('Model changed while freezing.')
        temp.replace(frozen/'model.pt')
    for name in selected['code_hashes']:
        target=frozen/name
        if not target.exists():shutil.copyfile(Path(__file__).parent/name,target)
    for name in ['improve_compare.py','improve_final.py','improve_app.py']:
        target=frozen/name
        if not target.exists():shutil.copyfile(Path(__file__).parent/name,target)
    if not (frozen/'selection.json').exists():shutil.copyfile(selection_path,frozen/'selection.json')
    if not (frozen/'reserved_test_users.npy').exists():shutil.copyfile(args.reserved,frozen/'reserved_test_users.npy')
    write(args.run/'final_progress.json',dict(state='running',phase='loading',pid=os.getpid()))
    torch.set_num_threads(4)
    device=choose_device() if args.device=='auto' else torch.device(args.device)
    ranker=Ranker(args.data,frozen/'model.pt',device)
    if ranker.data.manifest['encoded_sha256']!=protocol['data_sha256']:
        raise ValueError('Wrong interaction dataset.')
    if np.any(reserved<0) or np.any(reserved>=ranker.data.manifest['users']):
        raise ValueError('Reserved user index out of range.')
    if np.any(np.diff(ranker.data.indptr['test'])[reserved]<=0):
        raise ValueError('A reserved user has no test positives.')
    users=np.array([int(u) for u in reserved if context_for(ranker,int(u)) is not None],dtype=np.int64)
    if not len(users):raise ValueError('No reserved users have five displayable input songs.')
    print(f'Frozen method: {selected["method"]} | checkpoint {ranker.step:,} | device {device}',flush=True)
    print(f'Reserved users: {len(reserved):,}; eligible: {len(users):,}; excluded: {len(reserved)-len(users):,}.',flush=True)
    weight=float(selected['neural_weight'])
    methods={'Popularity':None,'Neural':1.,'Co-listening':0.}
    chosen_label='Neural' if weight==1 else 'Co-listening' if weight==0 else selected['method']
    methods[chosen_label]=weight
    weights=sorted({w for w in methods.values() if w is not None})
    con=sqlite3.connect(args.run/'final_evaluation.sqlite')
    con.execute('CREATE TABLE IF NOT EXISTS scores (user INTEGER,method TEXT,recall REAL,'
        'precision REAL,ndcg REAL,shown INTEGER,artists INTEGER,ranking TEXT,PRIMARY KEY(user,method))')
    completed={int(row[0]) for row in con.execute(
        'SELECT user FROM scores GROUP BY user HAVING COUNT(*)=?',(len(methods),))}
    pending=[int(u) for u in users if int(u) not in completed]
    for start in range(0,len(pending),args.batch_size):
        if STOP:
            write(args.run/'final_progress.json',dict(state='stopped',resumable=True));return
        batch=pending[start:start+args.batch_size]
        contexts=[context_for(ranker,u) for u in batch]
        neural=ranker.neural_scores(contexts)
        with con:
            for row,user in enumerate(batch):
                known=ranker.data.get(user)
                rankings=ranker.rankings(contexts[row],known,neural[row],weights)
                popular=ranker.policy.select(ranker.data.popularity,known)
                positives=ranker.data.get(user,'test')
                for name,w in methods.items():
                    ranking=popular if w is None else rankings[w]
                    metrics=user_metrics(ranking,positives)
                    artists=len({ranker.policy.keys[int(i)][0] for i in ranking})
                    con.execute('INSERT OR REPLACE INTO scores VALUES (?,?,?,?,?,?,?,?)',
                        (user,name,metrics['recall_at_10'],metrics['precision_at_10'],metrics['ndcg_at_10'],
                         len(ranking),artists,json.dumps([int(i) for i in ranking])))
        done=len(completed)+min(start+len(batch),len(pending))
        write(args.run/'final_progress.json',dict(state='running',phase='final test',pid=os.getpid(),
            users_done=done,users_total=len(users)))
        if start==0 or done//200!=(done-len(batch))//200 or done==len(users):
            print(f'Final test: {done:,}/{len(users):,} users',flush=True)
    rows=[]
    for name in methods:
        n,r,p,d,s,a=con.execute('SELECT COUNT(*),AVG(recall),AVG(precision),AVG(ndcg),AVG(shown),AVG(artists) '
                               'FROM scores WHERE method=?',(name,)).fetchone()
        recommended=set()
        for rec, in con.execute('SELECT ranking FROM scores WHERE method=?',(name,)):
            recommended.update(json.loads(rec))
        rows.append(dict(method=name,users=n,recall_at_10=r,precision_at_10=p,ndcg_at_10=d,
            mean_tracks_shown=s,mean_artist_credits=a,unique_recommended_songs=len(recommended),
            catalogue_coverage=len(recommended)/ranker.data.manifest['songs']))
    differences=np.array([r[0] for r in con.execute(
        'SELECT a.ndcg-b.ndcg FROM scores a JOIN scores b ON a.user=b.user '
        'WHERE a.method=? AND b.method="Neural" ORDER BY a.user',(chosen_label,))])
    rng=np.random.default_rng(92271);bootstrap=[]
    for _ in range(20):
        indices=rng.integers(0,len(differences),size=(100,len(differences)))
        bootstrap.extend(differences[indices].mean(1).tolist())
    result=dict(selected_method=chosen_label,checkpoint_step=ranker.step,
        neural_weight=weight,reserved_users=len(reserved),evaluated_users=len(users),
        excluded_for_insufficient_displayable_inputs=len(reserved)-len(users),
        methods=rows,selected_minus_neural_ndcg=float(differences.mean()),
        selected_minus_neural_95_ci=list(map(float,np.quantile(bootstrap,[.025,.975]))),
        dataset=dict(users=ranker.data.manifest['users'],songs=ranker.data.manifest['songs']),
        final_test=True,method_chosen_before_test=True,reselected_using_test=False,
        scenario='warm-item random holdout; five training songs as input; not a temporal forecast',
        subjective_enjoyment_measured=False)
    with (args.run/'Final_results.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['Method','Users','Recall@10 (%)','Precision@10 (%)',
            'NDCG@10','Mean artist credits','Catalogue coverage (%)'])
        for r in rows:writer.writerow([r['method'],r['users'],100*r['recall_at_10'],100*r['precision_at_10'],
                                      r['ndcg_at_10'],r['mean_artist_credits'],100*r['catalogue_coverage']])
    lines=['FINAL HELD-OUT TEST RESULTS',f'Frozen method: {chosen_label}',f'Checkpoint: {ranker.step}',
           f'Evaluated reserved users: {len(users)} / {len(reserved)}',
           'No training or method selection was performed using these test results.','']
    for r in rows:
        lines.append(f'{r["method"]}: Recall@10 {r["recall_at_10"]:.3%}; Precision@10 {r["precision_at_10"]:.3%}; '
                     f'NDCG@10 {r["ndcg_at_10"]:.5f}; mean artist credits {r["mean_artist_credits"]:.2f}.')
    lines.extend(['','Protocol: five distinct named training songs; exclude all known training items; '
        'full catalogue; the website metadata/deduplication/artist-diversity rules apply.',
        'These are hidden-interaction metrics, not a count of personally enjoyable recommendations.',
        'The fixed selected method remains selected even if a baseline scores higher on this test.'])
    (args.run/'Final_results.txt').write_text('\n'.join(lines)+'\n')
    write(output,result)
    write(args.run/'final_progress.json',dict(state='complete',users_done=len(users),users_total=len(users)))
    print('\n'.join(lines),flush=True);con.close()

def prepare(project):
    global PROJECT,RUN,RESERVED
    PROJECT=Path(project).resolve();RUN=PROJECT/'hybrid_improvement_v1'
    RESERVED=PROJECT/'discovery_run_v1/reserved_test_users.npy'
    for p in [RUN/'selection.json',RUN/'serving.pt',RESERVED]:
        if not p.exists():raise FileNotFoundError(p)
    selected=json.loads((RUN/'selection.json').read_text())
    print('Frozen choice for final evaluation:',selected['method'])
    print('Checkpoint:',selected['checkpoint_step'])
    print('Reserved test users:',len(np.load(RESERVED)))
    print('Ready. No test evaluation has started.')

def _ready():
    if PROJECT is None:raise RuntimeError('Run the final-evaluation setup cell first.')

def start():
    _ready()
    if (RUN/'final_test.json').exists():
        print('Final test already saved. Run the status cell to view it.');return
    jobs=subprocess.run(['ps','-axo','command='],capture_output=True,text=True,check=True).stdout
    if any(str(PROJECT/name) in line for line in jobs.splitlines() for name in
           ['restart_train.py','discovery_train.py','improve_compare.py','improve_final.py']):
        print('A model job is already active. Do not start another.');return
    command=[sys.executable,'-u',str(PROJECT/'improve_final.py'),'--data',str(PROJECT/'restart_data'),
        '--run',str(RUN),'--reserved',str(RESERVED),'--batch-size','8']
    with (RUN/'final_evaluation.log').open('a') as log:
        process=subprocess.Popen(command,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    write(RUN/'final_process.json',dict(pid=process.pid,command=command))
    print('Final evaluation started. Process:',process.pid)
    print('Use the status cell. Re-running start() after completion will not retest.')

def status():
    _ready()
    p=RUN/'final_progress.json'
    if p.exists():print(p.read_text())
    p=RUN/'final_test.json'
    if p.exists():
        result=json.loads(p.read_text())
        print('\nSelected method:',result['selected_method'])
        for r in result['methods']:
            print(f'{r["method"]}: Recall {r["recall_at_10"]:.2%} | Precision {r["precision_at_10"]:.2%} | '
                  f'NDCG {r["ndcg_at_10"]:.5f} ({r["users"]:,} users)')
        print('\nReport:',RUN/'Final_results.txt')
        print('Table:',RUN/'Final_results.csv')
    else:
        from collections import deque
        p=RUN/'final_evaluation.log'
        if p.exists():
            with p.open() as stream:print(''.join(deque(stream,maxlen=4)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--reserved',type=Path,required=True)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--device',choices=['auto','cpu','mps'],default='auto');args=p.parse_args()
    if args.batch_size<=0:p.error('Batch size must be positive.')
    signal.signal(signal.SIGTERM,stop_signal);signal.signal(signal.SIGINT,stop_signal)
    try:run_test(args)
    except Exception as error:
        write(args.run/'final_progress.json',dict(state='failed',error=str(error),resumable=True))
        raise
