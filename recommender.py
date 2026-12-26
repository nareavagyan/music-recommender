"""Load the trained autoencoder and turn favorite songs into recommendations."""

from collections import defaultdict
import json
from pathlib import Path

import torch
from torch import nn


def title_key(item):
    """Treat repeated artist/title entries as the same displayed song."""
    return (item["artist"].strip().casefold(), item["title"].strip().casefold())


class MusicRecommender:
    def __init__(self, folder):
        folder = Path(folder)
        checkpoint = torch.load(
            folder / "music_recommender.pt",
            map_location="cpu",
            weights_only=True,
        )
        self.song_ids = checkpoint["song_ids"]
        if len(self.song_ids) != len(set(self.song_ids)):
            raise ValueError("The saved song catalog contains repeated IDs.")
        self.song_to_index = {
            song_id: index for index, song_id in enumerate(self.song_ids)
        }

        # This is the same architecture you trained in the notebook.
        self.model = nn.Sequential(
            nn.Linear(len(self.song_ids), 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, len(self.song_ids)),
        )
        self.model.load_state_dict(checkpoint["model_state"], strict=True)
        self.model.eval()
        self.model.requires_grad_(False)

        lookup = json.loads((folder / "song_metadata.json").read_text(encoding="utf-8"))
        ambiguous = set(lookup.get("ambiguous_song_ids", []))
        self.metadata = {
            song_id: lookup["songs"][song_id]
            for song_id in self.song_ids
            if song_id in lookup["songs"]
            and song_id not in ambiguous
            and lookup["songs"][song_id].get("artist", "").strip()
            and lookup["songs"][song_id].get("title", "").strip()
        }
        if len(self.metadata) < 20:
            raise ValueError("Too few catalog songs have usable names.")

        # Present one option per artist/title pair, while preserving model positions.
        representatives = {}
        for song_id in self.song_ids:
            if song_id in self.metadata:
                representatives.setdefault(title_key(self.metadata[song_id]), song_id)
        self.options = sorted(
            representatives.values(), key=lambda song_id: title_key(self.metadata[song_id])
        )
        self.option_set = set(self.options)
        self.example_ids = self._choose_example()

    def label(self, song_id):
        item = self.metadata[song_id]
        return f"{item['artist']} — {item['title']}"

    def _choose_example(self):
        wanted = [
            ("coldplay", "yellow"),
            ("coldplay", "clocks"),
            ("coldplay", "the scientist"),
        ]
        by_name = {title_key(self.metadata[song_id]): song_id for song_id in self.options}
        example = [by_name[key] for key in wanted if key in by_name]
        if len(example) == 3:
            return example

        artists = defaultdict(list)
        for song_id in self.song_ids:
            if song_id in self.option_set:
                artists[self.metadata[song_id]["artist"].casefold()].append(song_id)
        candidates = artists.get("coldplay", [])
        if len(candidates) < 3:
            candidates = max(artists.values(), key=len)
        return candidates[:3]

    def recommend(self, favorites, count=10):
        favorites = list(dict.fromkeys(favorites))
        if not 3 <= len(favorites) <= 10:
            raise ValueError("Choose between three and ten favorite songs.")
        if any(song_id not in self.option_set for song_id in favorites):
            raise ValueError("Choose songs from the searchable catalog.")
        if not 1 <= count <= 20:
            raise ValueError("The number of recommendations must be between 1 and 20.")

        positions = [self.song_to_index[song_id] for song_id in favorites]
        with torch.inference_mode():
            profile = torch.zeros((1, len(self.song_ids)), dtype=torch.float32)
            profile[0, positions] = 1.0
            scores = self.model(profile)[0]
            scores[positions] = float("-inf")
            ranked_positions = torch.argsort(scores, descending=True).tolist()

        # Hide missing/ambiguous labels and repeated recordings of selected songs.
        seen_titles = {title_key(self.metadata[song_id]) for song_id in favorites}
        results = []
        for position in ranked_positions:
            song_id = self.song_ids[position]
            if song_id not in self.metadata:
                continue
            item = self.metadata[song_id]
            key = title_key(item)
            if key in seen_titles:
                continue
            seen_titles.add(key)
            results.append({
                "rank": len(results) + 1,
                "song_id": song_id,
                "title": item["title"],
                "artist": item["artist"],
            })
            if len(results) == count:
                break
        return results
