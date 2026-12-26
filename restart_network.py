"""Full-catalogue denoising autoencoder. No song-count cap."""
import numpy as np
from pathlib import Path
import torch
from torch import nn


class Autoencoder(nn.Module):
    def __init__(self, songs, hidden=128, bottleneck=64):
        super().__init__()
        self.config = dict(songs=songs, hidden=hidden, bottleneck=bottleneck)
        self.network = nn.Sequential(
            nn.Linear(songs, hidden), nn.ReLU(),
            nn.Linear(hidden, bottleneck), nn.ReLU(),
            nn.Linear(bottleneck, hidden), nn.ReLU(),
            nn.Linear(hidden, songs))

    def forward(self, profiles):
        profiles = nn.functional.normalize(profiles, dim=1)
        return self.network(profiles)


def make_batch(data, users, rng=None, context=5, training=False):
    inputs = np.zeros((len(users), data.manifest['songs']), dtype=np.float32)
    targets = np.zeros_like(inputs) if training else None
    known = []
    for row, user in enumerate(users):
        items = data.get(user)
        known.append(items)
        if training:
            # Targets ONLY contain training songs. Most inputs match app usage.
            count = int(rng.integers(3, 11)) if rng.random() < .75 else max(1, int(.8 * len(items)))
            count = min(count, max(1, len(items) - 1))
            visible = rng.choice(items, count, replace=False)
            targets[row, items] = 1.
        else:
            visible = rng.choice(items, min(context, len(items)), replace=False) if context else items
        inputs[row, visible] = 1.
    return torch.from_numpy(inputs), None if targets is None else torch.from_numpy(targets), known


def choose_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('mps' if torch.backends.mps.is_available() else 'cpu')


def load_network(path, data, device='cpu'):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved['data_sha256'] != data.manifest['encoded_sha256']:
        raise ValueError('Checkpoint and dataset do not match.')
    model = Autoencoder(**saved['model_config'])
    model.load_state_dict(saved['model_state'])
    model.to(device).eval()
    model.evaluation_run_folder = Path(path).resolve().parent
    return model, saved


@torch.inference_mode()
def network_topk(model, profiles, known, k=100):
    model.eval()
    device = next(model.parameters()).device
    scores = model(profiles.to(device))
    for row, history in enumerate(known):
        scores[row, torch.as_tensor(np.asarray(history).copy(), device=device, dtype=torch.long)] = -torch.inf
    values, positions = scores.topk(min(k, scores.shape[1]), dim=1)
    positions[~torch.isfinite(values)] = -1
    return positions.cpu().numpy()


def fuse(neighbour_ranking, neural_ranking, neural_weight=.25, k=10):
    scores = {}
    for ranking, weight in [(neighbour_ranking, 1-neural_weight), (neural_ranking, neural_weight)]:
        if weight == 0:
            continue
        for rank, item in enumerate(ranking, 1):
            if item >= 0:
                scores[int(item)] = scores.get(int(item), 0.) + weight / (60 + rank)
    return sorted(scores, key=scores.get, reverse=True)[:k]
