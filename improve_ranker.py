"""Full-catalogue neural/co-listening ranking and a shared website policy."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import unicodedata

import numpy as np
import torch

from restart_data import Histories
from restart_network import load_network
from restart_neighbours import CoListening


def normal(value):
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())


def file_sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


class FastCoListening(CoListening):
    """Same weighted scores; omit zero-contribution rows when economical."""
    def scores(self, seeds):
        users = np.zeros(self.matrix.shape[0], dtype=np.float32)
        for item in np.unique(seeds):
            start, end = self.inverted.indptr[item:item+2]
            users[self.inverted.indices[start:end]] += self.item_weight[item]
        users *= self.user_weight
        active = np.flatnonzero(users)
        if not len(active):
            return np.zeros(self.matrix.shape[1], dtype=np.float32)
        if len(active) < self.matrix.shape[0] // 4:
            scores = self.matrix[active].T @ users[active]
        else:
            scores = self.matrix.T @ users
        return np.asarray(scores).ravel() * self.item_weight


class DisplayPolicy:
    def __init__(self, folder, data):
        folder = Path(folder)
        self.ids = json.loads((folder/'song_ids.json').read_text())
        self.positions = {song:i for i,song in enumerate(self.ids)}
        if len(self.ids) != data.manifest['songs']:
            raise ValueError('Song catalogue size mismatch.')
        with sqlite3.connect(folder/'metadata.sqlite') as con:
            self.names = {self.positions[song]:(artist,title)
                for song,artist,title in con.execute('SELECT song_id,artist,title FROM songs')
                if song in self.positions and artist and title}
        artists = {normal(a) for a,_ in self.names.values()}
        self.keys, self.members = {}, {}
        self.valid = np.zeros(len(self.ids), dtype=bool)
        for item,(artist,title) in self.names.items():
            a,t = normal(artist),normal(title)
            if 'karaoke' in a or 'tribute' in a or 'karaoke' in t or 'in the style of' in t:
                continue
            parts = [p.strip() for p in re.split(
                r'\s+(?:/|&|vs\.?|featuring|feat\.?)\s+', a, flags=re.I)]
            self.keys[item] = (a,t)
            self.members[item] = frozenset(parts) if len(parts)>1 and all(p in artists for p in parts) else frozenset([a])
            self.valid[item] = True
        representatives = {}
        for item,key in self.keys.items():
            previous = representatives.get(key)
            if previous is None or data.popularity[item] > data.popularity[previous]:
                representatives[key] = item
        self.entries = [(item,self.keys[item][0],self.keys[item][1],
                         normal(' '.join(self.names[item]))) for item in representatives.values()]

    def select(self, scores, excluded, k=10, per_artist=2):
        """Exact filtered top-k; expand search until k qualify or catalogue ends."""
        scores = np.asarray(scores)
        excluded = np.asarray(excluded, dtype=np.int64)
        usable = self.valid.copy()
        usable[excluded] = False
        usable &= np.isfinite(scores)
        candidates = np.flatnonzero(usable)
        seed_keys = {self.keys[int(i)] for i in excluded if int(i) in self.keys}
        take = min(256,len(candidates))
        while take:
            if take == len(candidates):
                chosen = candidates
            else:
                local = np.argpartition(-scores[candidates],take-1)[:take]
                chosen = candidates[local]
                # Include the entire boundary tie so item-ID tie breaking is exact.
                boundary = scores[chosen].min()
                chosen = candidates[scores[candidates]>=boundary]
            chosen = chosen[np.lexsort((chosen,-scores[chosen]))]
            seen,counts,result = set(seed_keys),Counter(),[]
            for item in chosen:
                item=int(item);key=self.keys[item];people=self.members[item]
                if key in seen or any(counts[p]>=per_artist for p in people):
                    continue
                seen.add(key);counts.update(people);result.append(item)
                if len(result)==k:
                    return result
            if take == len(candidates):
                return result
            take = min(len(candidates),take*4)
        return []


def reciprocal_ranks(scores, known):
    scores=np.asarray(scores,dtype=np.float32).copy()
    scores[np.asarray(known,dtype=np.int64)] = -np.inf
    order=np.argsort(-scores,kind='stable')
    result=np.empty(len(scores),dtype=np.float32)
    result[order]=1./(60.+np.arange(1,len(scores)+1,dtype=np.float32))
    result[~np.isfinite(scores)]=0.
    return result


class Ranker:
    def __init__(self, prepared, checkpoint, device='cpu'):
        self.data=Histories(prepared)
        self.policy=DisplayPolicy(prepared,self.data)
        self.model,saved=load_network(checkpoint,self.data,device=device)
        self.step=int(saved['step'])
        del saved
        self.neighbours=FastCoListening(self.data)

    @torch.inference_mode()
    def neural_scores(self, contexts):
        profiles=torch.zeros((len(contexts),self.data.manifest['songs']))
        for row,context in enumerate(contexts):
            profiles[row,context]=1.
        device=next(self.model.parameters()).device
        self.model.eval()
        scores=self.model(profiles.to(device)).cpu().numpy()
        if not np.isfinite(scores).all():
            raise FloatingPointError('Non-finite neural scores.')
        return scores

    def rankings(self, context, known, neural_scores, weights):
        # Score every ID. No fixed shortlist of songs is used for fusion.
        n=reciprocal_ranks(neural_scores,known)
        c=reciprocal_ranks(self.neighbours.scores(context),known)
        return {weight:self.policy.select(weight*n+(1-weight)*c,known)
                for weight in weights}

    def recommend(self, context, weight):
        context=np.unique(np.asarray(context,dtype=np.int64))
        neural=self.neural_scores([context])[0]
        ranking=self.rankings(context,context,neural,[weight])[weight]
        return [dict(rank=rank+1,song_id=self.policy.ids[item],
                     artist=self.policy.names[item][0],title=self.policy.names[item][1])
                for rank,item in enumerate(ranking)]
