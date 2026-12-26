"""Exact full-catalogue scoring followed by documented rank fusion."""
import json
from pathlib import Path
import numpy as np
from restart_network import make_batch, network_topk, fuse
from restart_data import user_metrics


def evaluate_methods(model, data, neighbours=None, split='validation', users=1000,
                     weights=(1.,), seed=572, batch_size=16):
    rng = np.random.default_rng(seed)
    eligible = np.flatnonzero((np.diff(data.indptr[split]) > 0) & (np.diff(data.indptr['train']) >= 5))
    if not len(eligible):
        raise ValueError('No eligible checking users.')
    folder = getattr(model, 'evaluation_run_folder', None)
    reserved = Path(folder)/'reserved_test_users.npy' if folder else None
    use_reserved = split == 'test' and reserved is not None and reserved.exists()
    if use_reserved:
        selected = np.load(reserved)
        if len(np.unique(selected)) != len(selected) or not np.all(np.isin(selected, eligible)):
            raise ValueError('Reserved test users are invalid for these prepared histories.')
        if users and users < len(selected):
            selected = selected[:users]
    else:
        selected = rng.choice(eligible, min(users, len(eligible)), replace=False) if users else eligible
    records = {weight: [] for weight in weights}
    for start in range(0, len(selected), batch_size):
        batch_users = selected[start:start+batch_size]
        profiles, _, known = make_batch(data, batch_users, rng, context=5)
        neural_ranks = network_topk(model, profiles, known, k=100)
        for row, user in enumerate(batch_users):
            visible = np.flatnonzero(profiles[row].numpy())
            neighbour_ranks = neighbours.recommend(visible, known[row], 100) if neighbours else []
            for weight in weights:
                if weight != 1 and neighbours is None:
                    raise ValueError('Neighbour model required for this weight.')
                ranking = fuse(neighbour_ranks, neural_ranks[row], weight)
                records[weight].append(user_metrics(ranking, data.get(user, split)))
    return [dict(neural_weight=float(weight), split=split, users=len(selected),
                 catalogue_size=data.manifest['songs'], input_songs=5, reserved_test_cohort=bool(use_reserved),
                 candidate_policy='all song IDs except all known training items; fuse top 100 from each method',
                 **{key: float(np.mean([r[key] for r in values])) for key in values[0]})
            for weight, values in records.items()]


def select_and_export(model, data, run, neighbours, checkpoint_step):
    import torch
    run = Path(run)
    if (run/'final_test.json').exists():
        raise RuntimeError('Final test already recorded. Use a new experiment folder for further development.')
    status_file = run/'progress.json'
    if status_file.exists() and json.loads(status_file.read_text()).get('stop_reason') == 'pilot step limit':
        raise RuntimeError('The pilot alone has finished. Run full training before final selection.')
    last = torch.load(run/'last.pt', map_location='cpu', weights_only=True)
    completed_pass = last['epoch'] > 1 or last['cursor'] >= data.manifest['users']
    del last
    if not completed_pass:
        raise RuntimeError('Only the pilot or an incomplete first epoch has run. Finish at least one full training epoch before final selection.')
    results = evaluate_methods(model, data, neighbours, weights=(0., .25, .5, .75, 1.))
    winner = max(results, key=lambda row: row['ndcg_at_10'])
    torch.save(dict(model_config=model.config, model_state={k:v.cpu() for k,v in model.state_dict().items()},
                    data_sha256=data.manifest['encoded_sha256'], step=checkpoint_step), run/'serving.pt')
    selection = dict(results=results, selected=winner, checkpoint_step=checkpoint_step,
                     test_used_for_selection=False, eight_out_of_ten_demonstrated=False)
    (run/'selection.json').write_text(json.dumps(selection, indent=2))
    return results, winner
