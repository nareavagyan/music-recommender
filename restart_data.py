import json, math
from pathlib import Path
import numpy as np

class Histories:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.manifest = json.loads((self.folder / "manifest.json").read_text())
        self.indptr = {}
        self.items = {}
        self.plays = {}
        for name in ("train", "validation", "test"):
            self.indptr[name] = np.load(self.folder / f"{name}_indptr.npy", mmap_mode="r")
            self.items[name] = np.load(self.folder / f"{name}_items.npy", mmap_mode="r")
            self.plays[name] = np.load(self.folder / f"{name}_plays.npy", mmap_mode="r")
        self.popularity = np.load(self.folder / "popularity.npy")
        proposal = self.popularity.astype(np.float64) ** .75
        self.negative_cdf = np.cumsum(proposal / proposal.sum())
        self.negative_cdf[-1] = 1.

    def get(self, user, split="train"):
        start, stop = self.indptr[split][user:user + 2]
        return self.items[split][start:stop]

def user_metrics(predictions, relevant, k=10):
    relevant = set(relevant)
    if not relevant:
        raise ValueError("Recall is undefined without held-out positives")
    matches = [int(item in relevant) for item in predictions[:k]]
    hits = sum(matches)
    dcg = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(matches))
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(k, len(relevant))))
    return {"recall_at_10": hits / len(relevant), "precision_at_10": hits / k,
            "ndcg_at_10": dcg / ideal, "hit_rate_at_10": float(hits > 0),
            "precision_ceiling_at_10": min(k, len(relevant)) / k}
