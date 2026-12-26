"""Experimental hidden-song fine-tuning; run explicitly from the notebook.

All catalogue columns are retained. Only training interactions form the loss.
Baseline and candidate use identical fixed validation inputs. Never runs a test.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import time

import numpy as np
import torch

from restart_data import Histories
from restart_network import Autoencoder, choose_device
from restart_evaluate import evaluate_methods

STOP = False


def request_stop(*_):
    global STOP
    STOP = True


def atomic_json(path, value):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    os.replace(temporary, path)


def atomic_checkpoint(path, value):
    temporary = path.with_suffix('.pt.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    return value


def make_hidden_batch(data, users, rng):
    """Targets never include visible input songs, validation or test songs."""
    inputs = np.zeros((len(users), data.manifest['songs']), dtype=np.float32)
    targets = np.zeros_like(inputs)
    for row, user in enumerate(users):
        start, end = map(int, data.indptr['train'][user:user + 2])
        items = np.asarray(data.items['train'][start:end])
        plays = np.asarray(data.plays['train'][start:end], dtype=np.float32)
        if len(items) < 2:
            raise ValueError('Need at least two training songs for hidden-song learning.')
        count = int(rng.integers(3, 11)) if rng.random() < .75 else int(.8 * len(items))
        count = min(max(1, count), len(items) - 1)
        visible = rng.choice(len(items), count, replace=False)
        hidden = np.ones(len(items), dtype=bool)
        hidden[visible] = False
        inputs[row, items[visible]] = 1.
        targets[row, items[hidden]] = np.minimum(1. + np.log1p(plays[hidden]), 5.)
    return torch.from_numpy(inputs), torch.from_numpy(targets)


def hidden_loss(logits, inputs, targets):
    # A finite mask avoids the undefined 0 * -inf in cross-entropy.
    logits = logits.masked_fill(inputs > 0, -1e9)
    logp = torch.log_softmax(logits, dim=1)
    return -(targets * logp).sum(1).div(targets.sum(1).clamp_min(1.)).mean()


def train(args):
    global STOP
    STOP = False
    if (args.run / 'final_test.json').exists():
        raise RuntimeError('This experiment has a final test. Choose a new run folder.')
    if args.run.resolve() == args.source.resolve().parent:
        raise ValueError('Fine-tuning must use a separate run folder.')
    args.run.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(4321)
    rng = np.random.default_rng(4321)
    data = Histories(args.data)
    device = choose_device() if args.device == 'auto' else torch.device(args.device)
    eligible = np.flatnonzero(np.diff(data.indptr['train']) >= 2)
    if not len(eligible):
        raise ValueError('No users with at least two training songs.')
    with args.source.open('rb') as source_file:
        source_digest = hashlib.file_digest(source_file, 'sha256').hexdigest()
    settings = dict(objective='hidden_only_capped_log_play_weights_v1',
                    data_sha256=data.manifest['encoded_sha256'],
                    source=str(args.source.resolve()), source_sha256=source_digest,
                    batch_size=args.batch_size,
                    learning_rate=args.lr, validation_users=args.validation_users,
                    validation_seed=572, check_every=args.check_every, patience=args.patience,
                    eligible_training_users=len(eligible), all_users=data.manifest['users'],
                    songs=data.manifest['songs'], test_used=False)
    metadata = args.run / 'experiment.json'
    if metadata.exists():
        if json.loads(metadata.read_text()) != settings:
            raise ValueError('Settings changed. Keep the existing settings or use a new folder.')
    elif (args.run / 'last.pt').exists():
        raise ValueError('Existing checkpoint has no experiment settings. Use a new folder.')
    else:
        atomic_json(metadata, settings)

    previous = args.run / 'last.pt'
    saved = torch.load(previous if previous.exists() else args.source,
                       map_location='cpu', weights_only=True)
    if saved['data_sha256'] != data.manifest['encoded_sha256']:
        raise ValueError('Dataset does not match checkpoint.')
    model = Autoencoder(**saved['model_config']).to(device)
    model.load_state_dict(saved['model_state'])
    if model.config['songs'] != data.manifest['songs']:
        raise ValueError('Wrong catalogue size.')
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=1e-5, foreach=False)
    source_step = int(saved['step'])
    step, epoch, cursor, stale, best_step = source_step, 1, 0, 0, source_step
    order = rng.permutation(eligible)
    history, baseline = [], None
    best, total_loss, total_users = -1., 0., 0
    if previous.exists():
        if saved.get('objective') != settings['objective']:
            raise ValueError('Checkpoint objective does not match this trainer.')
        optimizer.load_state_dict(saved['optimizer'])
        step, epoch, cursor, stale, best_step, source_step = [saved[key] for key in
            ('step', 'epoch', 'cursor', 'stale', 'best_step', 'source_step')]
        best, baseline, history = saved['best'], saved['baseline'], saved['history']
        total_loss, total_users = saved['loss_sum'], saved['users_seen']
        order = saved['order'].numpy()
        rng.bit_generator.state = saved['numpy_rng']
        torch.set_rng_state(saved['torch_rng'])
        if device.type == 'mps' and 'mps_rng' in saved:
            torch.mps.set_rng_state(saved['mps_rng'])
    else:
        print('Measuring starting checkpoint on fixed validation users...', flush=True)
        baseline = evaluate_methods(model, data, users=args.validation_users,
                                    batch_size=min(16, args.batch_size))[0]
        best = baseline['ndcg_at_10']
        atomic_json(args.run / 'baseline_validation.json', baseline)
        # Inference-only backup: retains starting weights if fine-tuning fails.
        atomic_checkpoint(args.run / 'starting.pt', dict(model_config=model.config,
            model_state=cpu_tree(model.state_dict()), data_sha256=settings['data_sha256'],
            step=source_step, selected_kind='starting_checkpoint'))
        shutil.copyfile(args.run / 'starting.pt', args.run / 'best.pt')
        reserved = args.source.parent / 'reserved_test_users.npy'
        if reserved.exists():
            shutil.copyfile(reserved, args.run / 'reserved_test_users.npy')
    del saved
    print(f'Device: {device} | songs: {data.manifest["songs"]:,} | '
          f'eligible users: {len(eligible):,} | resumed step: {step}', flush=True)
    print('Starting validation:', json.dumps(baseline), flush=True)
    started, last_check = time.monotonic(), step
    stop_reason = 'epoch limit'

    def checkpoint():
        state = dict(model_config=model.config, model_state=cpu_tree(model.state_dict()),
            data_sha256=settings['data_sha256'], optimizer=cpu_tree(optimizer.state_dict()),
            objective=settings['objective'], source_step=source_step, step=step,
            epoch=epoch, cursor=cursor, stale=stale, best=best, best_step=best_step,
            order=torch.from_numpy(order.copy()), numpy_rng=rng.bit_generator.state,
            torch_rng=torch.get_rng_state(), history=history, baseline=baseline,
            loss_sum=total_loss, users_seen=total_users)
        if device.type == 'mps':
            state['mps_rng'] = torch.mps.get_rng_state()
        return state

    while epoch <= args.epochs:
        if cursor >= len(order):
            epoch += 1
            cursor = 0
            order = rng.permutation(eligible)
            if epoch > args.epochs:
                break
        users = order[cursor:cursor + args.batch_size]
        inputs, targets = make_hidden_batch(data, users, rng)
        inputs, targets = inputs.to(device), targets.to(device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = hidden_loss(model(inputs), inputs, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError('Loss became non-finite; inspect the saved checkpoint.')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        cursor += len(users)
        step += 1
        total_loss += float(loss.item()) * len(users)
        total_users += len(users)
        status = dict(state='running', pid=os.getpid(), epoch=epoch, step=step,
            new_training_steps=step-source_step, users_processed_in_epoch=cursor,
            users_per_epoch=len(order), training_loss=total_loss/total_users, device=str(device))
        if step % 20 == 0:
            atomic_json(args.run / 'progress.json', status)
            print(f'Epoch {epoch} | step {step} | users {cursor:,}/{len(order):,} | '
                  f'hidden-song loss {total_loss/total_users:.4f}', flush=True)
        time_up = time.monotonic() - started >= args.hours * 3600
        end_epoch = cursor >= len(order)
        if step-last_check >= args.check_every or end_epoch or time_up or STOP:
            status['state'] = 'validating'
            atomic_json(args.run / 'progress.json', status)
            result = evaluate_methods(model, data, users=args.validation_users,
                                      batch_size=min(16, args.batch_size))[0]
            improved = result['ndcg_at_10'] > best + .0001
            if improved:
                best, stale, best_step = result['ndcg_at_10'], 0, step
            else:
                stale += 1
            record = dict(epoch=epoch, step=step, training_loss=total_loss/total_users,
                          validation=result, improved=improved)
            history.append(record)
            state = checkpoint()
            atomic_checkpoint(args.run / 'last.pt', state)
            if improved:
                atomic_checkpoint(args.run / 'best.pt', dict(model_config=state['model_config'],
                    model_state=state['model_state'], data_sha256=state['data_sha256'],
                    step=step, selected_kind='fine_tuned'))
            del state
            atomic_json(args.run / 'history.json', history)
            atomic_json(args.run / 'validation_selection.json', dict(best_step=best_step,
                starting_ndcg=baseline['ndcg_at_10'], best_ndcg=best,
                improved_over_start=best_step != source_step, test_used=False))
            print(json.dumps(record), flush=True)
            last_check = step
            if STOP or time_up or stale >= args.patience:
                stop_reason = ('requested stop' if STOP else 'time limit' if time_up
                               else 'validation early stopping')
                break
    atomic_json(args.run / 'progress.json', dict(state='stopped', epoch=epoch, step=step,
        training_loss=total_loss/max(total_users,1), stop_reason=stop_reason,
        best_step=best_step, starting_validation_ndcg=baseline['ndcg_at_10'],
        best_validation_ndcg=best, improved_over_start=best_step != source_step))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--hours', type=float, default=4)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--check-every', type=int, default=2000)
    parser.add_argument('--validation-users', type=int, default=1000)
    parser.add_argument('--patience', type=int, default=4)
    parser.add_argument('--lr', type=float, default=.0001)
    parser.add_argument('--device', choices=['auto','cpu','mps'], default='auto')
    args = parser.parse_args()
    if min(args.epochs, args.hours, args.batch_size, args.check_every,
           args.validation_users, args.patience, args.lr) <= 0:
        parser.error('Training and validation settings must be positive.')
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    train(args)
