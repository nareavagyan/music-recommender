"""Stream the complete Taste Profile file; keep every observed song ID.

No popularity cap, no first-million-row sample, and no dense user-song matrix.
The original play counts are preserved. Nothing in the old project is changed.
"""

import argparse
import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


ROOT = Path(__file__).resolve().parent


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def encode(values, lookup):
    local, unique = pd.factorize(values, sort=False)
    codes = np.empty(len(unique), dtype=np.int32)
    for i, value in enumerate(unique):
        codes[i] = lookup.setdefault(value, len(lookup))
    return codes[local]


def split_histories(matrix, seed=42):
    """Fixed per-user 80/10/10 split, then repair zero-training-support items.

    A randomly chosen held-out edge is moved to train for any item with zero
    training edges. This is explicitly a WARM-ITEM evaluation protocol. No song
    is deleted. Users with <5 songs contribute training data but no holdouts.
    """
    rng = np.random.default_rng(seed)
    roles = np.zeros(matrix.nnz, dtype=np.uint8)
    for user in range(matrix.shape[0]):
        start, stop = matrix.indptr[user:user + 2]
        n = int(stop - start)
        if n < 5:
            continue
        holdout = max(1, int(n * .1))
        order = rng.permutation(n) + start
        roles[order[:holdout]] = 1
        roles[order[holdout:2 * holdout]] = 2
    support = np.bincount(matrix.indices[roles == 0], minlength=matrix.shape[1])
    cold_items = np.flatnonzero(support == 0)
    if len(cold_items):
        candidates = np.flatnonzero(np.isin(matrix.indices, cold_items))
        candidates = rng.permutation(candidates)
        _, first = np.unique(matrix.indices[candidates], return_index=True)
        roles[candidates[first]] = 0
    return roles, len(cold_items)


def build_metadata(folder, source_folder):
    """Only display trustworthy, unambiguous artist/title labels.

    Training keeps all IDs. Known bad matches remain in the research catalogue
    but cannot be offered as named songs in the app. The exclusions are counted.
    """
    source = source_folder / "unique_tracks.txt"
    if not source.exists():
        return {"status": "not_available", "message": "Training works without song names."}
    song_ids = json.loads((folder / "song_ids.json").read_text())
    catalog = set(song_ids)
    bad, accepted = set(), set()
    for filename, target in [("sid_mismatches.txt", bad),
                             ("sid_matches_manually_accepted.txt", accepted)]:
        path = source_folder / filename
        if path.exists():
            target.update(re.findall(r"\bSO[A-Z0-9]{16}\b", path.read_text()))
    bad -= accepted
    names, ambiguous = {}, set()
    rows = 0
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            rows += 1
            parts = line.rstrip("\r\n").split("<SEP>", 3)
            if len(parts) != 4:
                raise ValueError(f"Invalid metadata row {rows}; the download may be incomplete")
            _, song, artist, title = parts
            if song not in catalog or song in bad or song in ambiguous:
                continue
            artist, title = artist.strip(), title.strip()
            if not artist or not title:
                continue
            value = (artist, title)
            if song in names and tuple(v.casefold() for v in names[song]) != tuple(v.casefold() for v in value):
                ambiguous.add(song)
                names.pop(song)
            else:
                names[song] = value
    # The published file is one million metadata rows. Reject partial downloads.
    if rows != 1_000_000:
        raise ValueError(f"Expected 1,000,000 metadata rows, got {rows:,}; finish the download first")
    path = folder / "metadata.sqlite"
    path.unlink(missing_ok=True)
    with sqlite3.connect(path) as con:
        con.execute("CREATE TABLE songs (song_id TEXT PRIMARY KEY, artist TEXT NOT NULL, title TEXT NOT NULL)")
        con.executemany("INSERT INTO songs VALUES (?, ?, ?)",
                        ((song, *value) for song, value in names.items()))
        con.execute("CREATE INDEX artist_index ON songs(artist COLLATE NOCASE)")
    artists = sorted({value[0].casefold() for value in names.values()})
    artist_lookup = {name: index + 1 for index, name in enumerate(artists)}
    artist_ids = np.array([artist_lookup[names[song][0].casefold()] if song in names else 0
                           for song in song_ids], dtype=np.int32)
    np.save(folder / "artist_ids.npy", artist_ids)
    save_json(folder / "artist_names.json", artists)
    return {"status": "ready", "source_rows": rows, "named_songs": len(names),
            "artists": len(artists),
            "known_bad_match_ids_hidden": len(bad & catalog),
            "ambiguous_ids_hidden": len(ambiguous),
            "all_song_ids_retained_for_training": True}


def prepare(args):
    output = args.output.resolve()
    if (output / "manifest.json").exists():
        raise FileExistsError(f"Prepared data already exists at {output}; use a new output folder")
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    users, songs = {}, {}
    raw_rows, raw_items, raw_counts = [output / name for name in ("rows.tmp", "items.tmp", "counts.tmp")]
    scanned = 0
    digest = hashlib.sha256()
    streams = [p.open("wb") for p in (raw_rows, raw_items, raw_counts)]
    try:
        with pd.read_csv(args.source, sep="\t", header=None,
                         names=["user", "song", "plays"],
                         dtype={"user": "string", "song": "string", "plays": "int64"},
                         chunksize=500_000, nrows=args.max_rows) as reader:
            for chunk in reader:
                if chunk.isna().any().any() or (chunk.plays <= 0).any():
                    raise ValueError("Missing data or non-positive play counts found")
                if (chunk.plays > np.iinfo(np.uint32).max).any():
                    raise ValueError("Play count exceeds uint32 range")
                row = encode(chunk.user, users)
                item = encode(chunk.song, songs)
                plays = chunk.plays.to_numpy(dtype=np.uint32)
                for values, stream in zip((row, item, plays), streams):
                    stream.write(values.tobytes())
                    digest.update(values.tobytes())
                scanned += len(chunk)
                if scanned % 5_000_000 == 0 or args.max_rows:
                    print(f"Scanned {scanned:,} records | {len(users):,} users | {len(songs):,} songs", flush=True)
    finally:
        for stream in streams:
            stream.close()
    row = np.memmap(raw_rows, dtype=np.int32, mode="r")
    item = np.memmap(raw_items, dtype=np.int32, mode="r")
    values = np.memmap(raw_counts, dtype=np.uint32, mode="r")
    matrix = csr_matrix((values.astype(np.uint64), (row, item)), shape=(len(users), len(songs)))
    matrix.sort_indices()
    repeated_pairs = scanned - matrix.nnz
    print(f"Collected {matrix.nnz:,} unique pairs. Preparing fixed splits…", flush=True)
    roles, repaired = split_histories(matrix, args.seed)
    split_counts = {}
    for code, name in enumerate(("train", "validation", "test")):
        mask = roles == code
        counts = np.r_[0, np.cumsum(mask, dtype=np.int64)]
        indptr = counts[matrix.indptr]
        np.save(output / f"{name}_indptr.npy", indptr)
        np.save(output / f"{name}_items.npy", matrix.indices[mask].astype(np.int32))
        np.save(output / f"{name}_plays.npy", matrix.data[mask].astype(np.float32))
        split_counts[name] = int(indptr[-1])
    popularity = np.bincount(matrix.indices[roles == 0], minlength=len(songs))
    if np.any(popularity == 0):
        raise AssertionError("Every catalogue item must have training support")
    np.save(output / "popularity.npy", popularity)
    save_json(output / "song_ids.json", list(songs))
    save_json(output / "user_ids.json", list(users))
    metadata = {"status": "not_built_yet"}
    manifest = {"format_version": 1, "source": str(args.source.resolve()),
                "source_size_bytes": args.source.stat().st_size,
                "encoded_sha256": hashlib.sha256((digest.hexdigest() + f":split-v1:{args.seed}").encode()).hexdigest(), "seed": args.seed,
                "source_rows_read": scanned, "users": len(users), "songs": len(songs),
                "unique_user_song_pairs": int(matrix.nnz), "repeated_pairs_combined": repeated_pairs,
                "splits": split_counts, "all_input_users_and_items_retained": True,
                "catalogue_popularity_cap": None,
                "split_protocol": "per-user 80/10/10; users<5 train-only; move one heldout interaction to train for each zero-support item",
                "items_repaired_to_train": repaired, "evaluation_scenario": "warm-item random holdout; not a temporal forecast",
                "play_counts_preserved": True, "metadata": metadata,
                "prepare_seconds": round(time.monotonic() - started, 2),
                "partial_development_dataset": args.max_rows is not None}
    save_json(output / "manifest.json", manifest)
    del row, item, values
    for path in (raw_rows, raw_items, raw_counts):
        path.unlink()
    if not args.skip_metadata:
        manifest["metadata"] = build_metadata(output, args.metadata)
        save_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "full")
    parser.add_argument("--metadata", type=Path, default=ROOT / "source_metadata")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rows", type=int, help="Development only; omit to use the complete file")
    parser.add_argument("--skip-metadata", action="store_true")
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    if args.metadata_only:
        manifest = json.loads((args.output / "manifest.json").read_text())
        manifest["metadata"] = build_metadata(args.output, args.metadata)
        save_json(args.output / "manifest.json", manifest)
        print(json.dumps(manifest["metadata"], indent=2))
    elif args.source:
        prepare(args)
    else:
        parser.error("--source is required unless --metadata-only is used")
