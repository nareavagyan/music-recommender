import numpy as np
from scipy.sparse import csr_matrix

class CoListening:
    def __init__(self, data, item_power=.5):
        self.data = data
        self.matrix = csr_matrix((np.ones(len(data.items["train"]), dtype=np.float32),
                                  data.items["train"], data.indptr["train"]),
                                 shape=(data.manifest["users"], data.manifest["songs"]))
        self.inverted = self.matrix.tocsc()
        self.user_weight = 1. / np.maximum(1., np.log1p(np.diff(data.indptr["train"])))
        self.item_weight = 1. / np.maximum(1., data.popularity.astype(np.float32)) ** item_power

    def scores(self, seed_items):
        users = np.zeros(self.matrix.shape[0], dtype=np.float32)
        for item in seed_items:
            start, stop = self.inverted.indptr[item:item + 2]
            listeners = self.inverted.indices[start:stop]
            users[listeners] += self.item_weight[item]
        users *= self.user_weight
        return np.asarray(self.matrix.T @ users).ravel() * self.item_weight

    def recommend(self, seed_items, excluded, k=10):
        scores = self.scores(seed_items)
        scores[np.asarray(excluded, dtype=np.int64)] = -np.inf
        take = min(k, len(scores))
        positions = np.argpartition(-scores, take - 1)[:take]
        positions = positions[np.argsort(-scores[positions], kind="stable")]
        positions[~np.isfinite(scores[positions])] = -1
        return positions
