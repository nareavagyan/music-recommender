"""Notebook controls. No work starts until start() or open_app() is called."""
import json
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys

from improve_ranker import file_sha256

PROJECT=PREP=SOURCE=RUN=None

def ready():
    if PROJECT is None:
        raise RuntimeError('Run Code 1 first to restore the notebook setup.')

def setup(project):
    global PROJECT,PREP,SOURCE,RUN
    PROJECT=Path(project).resolve();PREP=PROJECT/'restart_data'
    SOURCE=PROJECT/'discovery_run_v1/best.pt'
    RUN=PROJECT/'hybrid_improvement_v1'
    for path in [SOURCE,PREP/'manifest.json',PREP/'metadata.sqlite',
                 PROJECT/'restart_data.py',PROJECT/'restart_network.py',
                 PROJECT/'restart_neighbours.py']:
        if not path.is_file():raise FileNotFoundError(path)
    manifest=json.loads((PREP/'manifest.json').read_text())
    print(f'Ready. Training graph: {manifest["users"]:,} users; {manifest["songs"]:,} song IDs.')
    print('Uses your saved best neural model. No training or evaluation started.')
    print('Comparison folder:',RUN)

def commands():
    ready()
    result=subprocess.run(['ps','-axo','command='],capture_output=True,text=True,check=True)
    return result.stdout.splitlines()

def active():
    ready()
    return any(str(PROJECT/'improve_compare.py') in line and str(RUN) in line
               for line in commands())

def start():
    ready()
    if (RUN/'selection.json').exists():
        print('Comparison already complete. Run Code 3, then Code 4.');return
    jobs=[line for line in commands() if any(str(PROJECT/name) in line for name in
           ['restart_train.py','discovery_train.py','improve_compare.py'])]
    if jobs:
        print('A model job is already active. Use Code 3; do not launch a duplicate.');return
    RUN.mkdir(exist_ok=True)
    command=[sys.executable,'-u',str(PROJECT/'improve_compare.py'),
        '--data',str(PREP),'--checkpoint',str(SOURCE),'--run',str(RUN),
        '--tuning-users','1000','--confirmation-users','5000','--batch-size','8']
    with (RUN/'comparison.log').open('a') as log:
        process=subprocess.Popen(command,cwd=PROJECT,stdout=log,
                                 stderr=subprocess.STDOUT,start_new_session=True)
    (RUN/'process.json').write_text(json.dumps(dict(pid=process.pid,command=command),indent=2))
    print('Started automatic comparison. Process:',process.pid)
    print('First: 1,000 tuning users. Then: 5,000 separate validation users.')
    print('It runs in the background. Use Code 3 to check progress.')

def status():
    ready()
    print('Comparison active:',active())
    p=RUN/'progress.json'
    if p.exists():
        s=json.loads(p.read_text())
        print('State:',s.get('state'),'| Phase:',s.get('phase',''))
        if 'users_done' in s:print('Users checked:',s['users_done'],'/',s['users_total'])
        if 'error' in s:print('Error:',s['error'])
    for phase in ['tuning','confirmation']:
        p=RUN/(phase+'_results.json')
        if p.exists():
            print('\n'+phase.upper()+' — website display rules applied')
            for r in sorted(json.loads(p.read_text()),key=lambda x:-x['ndcg_at_10']):
                print(f'{r["method"]}: Recall {r["recall_at_10"]:.2%} | '
                      f'Precision {r["precision_at_10"]:.2%} | NDCG {r["ndcg_at_10"]:.5f} '
                      f'({r["users"]:,} users)')
    p=RUN/'selection.json'
    if p.exists():
        s=json.loads(p.read_text())
        print('\nSelected method:',s['method'])
        print('Candidate improvement supported:',s['adopted_candidate'])
        print('95% paired interval for NDCG change:',s['paired_bootstrap_95_ci'])
        print('Final test remains untouched.')
    p=RUN/'comparison.log'
    if p.exists():
        from collections import deque
        with p.open() as stream:lines=list(deque(stream,maxlen=3))
        print('\nLatest log:');print(''.join(lines))

def stop():
    ready()
    if not active():print('No active comparison process.');return
    pid=json.loads((RUN/'process.json').read_text())['pid']
    result=subprocess.run(['ps','-p',str(pid),'-o','command='],capture_output=True,text=True)
    if result.returncode or str(PROJECT/'improve_compare.py') not in result.stdout or str(RUN) not in result.stdout:
        raise RuntimeError('Process identity changed. No stop signal sent.')
    import os
    os.kill(pid,signal.SIGTERM)
    print('Stop requested. Completed batches are saved; Code 2 can resume later.')

def export():
    ready()
    p=RUN/'progress.json'
    if not p.exists() or json.loads(p.read_text()).get('state')!='complete':
        raise RuntimeError('Comparison is not complete. Wait and use Code 3.')
    selected=json.loads((RUN/'selection.json').read_text())
    if file_sha256(SOURCE)!=selected['checkpoint_sha256']:
        raise ValueError('The source checkpoint changed since comparison. Do not export it.')
    for name,digest in selected.get('input_hashes',{}).items():
        if file_sha256(PREP/name)!=digest:raise ValueError('Input changed: '+name)
    for name,digest in selected.get('code_hashes',{}).items():
        if file_sha256(PROJECT/name)!=digest:raise ValueError('Evaluated code changed: '+name)
    target=RUN/'serving.pt'
    if not target.exists() or file_sha256(target)!=selected['checkpoint_sha256']:
        temporary=RUN/'serving.pt.tmp'
        shutil.copyfile(SOURCE,temporary)
        if file_sha256(temporary)!=selected['checkpoint_sha256']:
            raise ValueError('Checkpoint changed during copy. Export not published.')
        temporary.replace(target)
    return selected

def open_app():
    selected=export()
    # Share the fixed address and startup checks with VS Code folder-open startup.
    from website_launcher import ensure_running
    url=ensure_running(PROJECT)
    print('Selected method:',selected['method'])
    from IPython.display import display,Markdown
    display(Markdown(f'[Open the improved recommender]({url})'))
