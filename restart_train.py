"""Separate, resumable training process, launched only by a notebook cell."""
import argparse
import json
import os
from pathlib import Path
import signal
import time
import numpy as np
import torch
from restart_data import Histories
from restart_network import Autoencoder, make_batch, choose_device
from restart_evaluate import evaluate_methods

stop_requested = False
def stop(signum, frame):
    global stop_requested
    stop_requested = True

def save(path, value):
    temp = path.with_suffix('.tmp')
    torch.save(value, temp)
    os.replace(temp, path)

def train(args):
    if (args.run/'final_test.json').exists():
        raise RuntimeError('This experiment is finalized. Use a new run folder for further development.')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    data = Histories(args.data)
    device = choose_device()
    model = Autoencoder(data.manifest['songs']).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.0005, weight_decay=1e-5, foreach=False)
    args.run.mkdir(parents=True, exist_ok=True)
    epoch, cursor, step, stale, best = 1, 0, 0, 0, -1.
    order = rng.permutation(data.manifest['users'])
    history = []
    previous = args.run/'last.pt'
    if previous.exists():
        cp = torch.load(previous, map_location='cpu', weights_only=False)
        if cp['data_sha256'] != data.manifest['encoded_sha256']:
            raise ValueError('Wrong prepared data for checkpoint.')
        model.load_state_dict(cp['model_state'])
        optimizer.load_state_dict(cp['optimizer'])
        epoch, cursor, step, stale, best = [cp[k] for k in ('epoch','cursor','step','stale','best')]
        order = cp['order'].numpy()
        rng.bit_generator.state = cp['numpy_rng']
        torch.set_rng_state(cp['torch_rng'])
        if device.type == 'mps' and 'mps_rng' in cp:
            torch.mps.set_rng_state(cp['mps_rng'])
        if device.type == 'cuda' and 'cuda_rng' in cp:
            torch.cuda.set_rng_state_all(cp['cuda_rng'])
        history = cp['history']
    print('Device:', device, '| songs:', data.manifest['songs'], '| resumed step:', step, flush=True)
    started = time.monotonic()
    last_check = step
    loss_sum, seen = 0., 0
    reason = 'epoch limit'
    while epoch <= args.epochs:
        if cursor >= len(order):
            epoch += 1
            cursor = 0
            order = rng.permutation(data.manifest['users'])
            if epoch > args.epochs:
                break
        batch_users = order[cursor:cursor+args.batch_size]
        inputs, targets, _ = make_batch(data, batch_users, rng, training=True)
        inputs, targets = inputs.to(device), targets.to(device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        logp = torch.log_softmax(logits, dim=1)
        loss = -(targets * logp).sum(1).div(targets.sum(1).clamp_min(1)).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite loss. Resume from previous checkpoint.')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        cursor += len(batch_users)
        step += 1
        loss_sum += loss.item()*len(batch_users)
        seen += len(batch_users)
        if step % 20 == 0:
            (args.run/'progress.json').write_text(json.dumps(dict(state='running',pid=os.getpid(),
                epoch=epoch,step=step,users_processed_in_epoch=cursor,users_per_epoch=len(order),
                training_loss=loss_sum/seen,device=str(device)),indent=2))
            print(f'Epoch {epoch} | step {step} | users {cursor:,}/{len(order):,} | loss {loss_sum/seen:.4f}',flush=True)
        time_up = time.monotonic()-started >= args.hours*3600
        limit = bool(args.max_steps and step >= args.max_steps)
        end_epoch = cursor >= len(order)
        if step-last_check >= args.check_every or end_epoch or time_up or limit or stop_requested:
            result = evaluate_methods(model,data,users=args.validation_users,batch_size=min(16,args.batch_size))[0]
            history.append(dict(step=step,epoch=epoch,training_loss=loss_sum/seen,validation=result))
            if result['ndcg_at_10'] > best + .0001:
                best, stale, improved = result['ndcg_at_10'], 0, True
            else:
                stale += 1
                improved = False
            cp=dict(model_config=model.config,model_state={k:v.detach().cpu() for k,v in model.state_dict().items()},
                    data_sha256=data.manifest['encoded_sha256'],optimizer=optimizer.state_dict(),
                    epoch=epoch,cursor=cursor,step=step,stale=stale,best=best,order=torch.from_numpy(order),
                    numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),history=history)
            if device.type=='mps': cp['mps_rng']=torch.mps.get_rng_state()
            if device.type=='cuda': cp['cuda_rng']=torch.cuda.get_rng_state_all()
            save(args.run/'last.pt',cp)
            if improved: save(args.run/'best.pt',cp)
            (args.run/'history.json').write_text(json.dumps(history,indent=2))
            print(json.dumps(history[-1]),flush=True)
            last_check=step
            if stop_requested or time_up or limit or (stale>=5 and (epoch>1 or end_epoch)):
                reason = ('requested stop' if stop_requested else 'time limit' if time_up else
                          'pilot step limit' if limit else 'validation early stopping')
                break
    (args.run/'progress.json').write_text(json.dumps(dict(state='stopped',epoch=epoch,step=step,
        training_loss=loss_sum/max(1,seen),stop_reason=reason,best_validation_ndcg=best),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--hours',type=float,default=8)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--check-every',type=int,default=2000)
    p.add_argument('--validation-users',type=int,default=1000)
    p.add_argument('--max-steps',type=int,default=0)
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    train(p.parse_args())
