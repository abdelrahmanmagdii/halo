"""Build Stage 1 views from the frozen v3 training split only."""

import hashlib
import json
import os
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from .build_items_v3 import N_NOISE, N_SHOW, NEAR_DUP_JACCARD, crng, make_items, read_jsonl, write_jsonl

REPO = Path(__file__).resolve().parents[2]
# The released dataset's files (census/, items/, sft/, grpo/, ncbi/), kept outside the checkout.
DATA = Path(os.environ.get("CELLANNOTATOR_DATA", REPO.parent / "cellannotator-data"))
ITEMS = DATA / "items"
OUTPUT = DATA / "sft"
TRAIN_COUNT = 1467
VIEWS_PER_LABEL = 90
SPLITS = ("train", "dev", "eval")
IDENTITY = ("dataset_id", "collection_id", "cl_id")


def cluster_id(row):
    return row["dataset_id"], row["cl_id"]


def validate_split(manifest, train, holdouts):
    for field in ("collections", "datasets"):
        groups = {split: set(manifest[field][split]) for split in SPLITS}
        for left, right in combinations(SPLITS, 2):
            if groups[left] & groups[right]:
                raise ValueError(f"{field} overlap between {left} and {right}")

    keys = set()
    for row in train:
        key = cluster_id(row)
        if key in keys:
            raise ValueError(f"duplicate training cluster {key}")
        keys.add(key)

    seen = {"train": keys}
    for split, rows in [("train", train), *holdouts.items()]:
        for row in rows:
            if row["collection_id"] not in manifest["collections"][split]:
                raise ValueError(f"collection overlap or unassigned {split} collection")
            if row["dataset_id"] not in manifest["datasets"][split]:
                raise ValueError(f"dataset overlap or unassigned {split} dataset")
        if split != "train":
            seen[split] = {cluster_id(row) for row in rows}

    for left, right in combinations(SPLITS, 2):
        if seen[left] & seen[right]:
            raise ValueError(f"cluster overlap between {left} and {right}")


def load_train(items=ITEMS):
    manifest = json.loads((items / "split.json").read_text())
    train = read_jsonl(items / "train_clusters.jsonl")
    holdouts = {
        split: [{field: row[field] for field in IDENTITY} for row in read_jsonl(items / f"{split}_items_all.jsonl")]
        for split in ("dev", "eval")
    }
    validate_split(manifest, train, holdouts)
    fine = [row for row in train if row["fine"] is True]
    if len(fine) != TRAIN_COUNT:
        raise ValueError(f"expected {TRAIN_COUNT} frozen fine clusters, found {len(fine)}")
    return fine


def views_for_cluster(cluster):
    """Ranked clean views favor the top markers. Noisy views start at eval's rank four."""
    clean, noisy = make_items(cluster)
    yield clean
    yield noisy
    rng = crng("stage1-views", *cluster_id(cluster))
    markers = cluster["markers"]
    marker_set = set(markers)
    pool = [gene for gene in cluster["background"] if gene not in marker_set]
    seen = {tuple(clean["genes"]), tuple(noisy["genes"])}
    for replica in (1, 2):
        for base in (clean, noisy):
            offset = N_NOISE if base["condition"] == "noisy" else 0
            ranked = markers[offset:]
            while True:
                # Keep the highest ranked markers and sample the tail without reordering ranks.
                ranks = sorted(rng.sample(range(10, len(ranked)), N_SHOW - 10))
                genes = ranked[:10] + [ranked[rank] for rank in ranks]
                variant = dict(base, genes=genes)
                if offset:
                    positions = sorted(rng.sample(range(N_SHOW), N_NOISE))
                    for position, gene in zip(positions, rng.sample(pool, N_NOISE), strict=True):
                        genes[position] = gene
                    variant["noise_positions"] = positions
                if tuple(genes) not in seen:
                    break
            seen.add(tuple(genes))
            material = f"{base['item_id']}|stage1|{replica}|{'|'.join(genes)}"
            variant["item_id"] = hashlib.sha256(material.encode()).hexdigest()[:16]
            yield variant


def build_views(clusters):
    by_label = defaultdict(list)
    for cluster in sorted(clusters, key=cluster_id):
        by_label[cluster["cl_id"]].append(cluster)

    views = []
    for label, members in sorted(by_label.items()):
        crng("stage1-cap", label).shuffle(members)
        per_cluster = [list(views_for_cluster(cluster)) for cluster in members]
        # Round-robin across clusters before retaining extra views of any one cluster.
        pairs = [
            cluster_views[pair_index : pair_index + 2]
            for pair_index in range(0, 6, 2)
            for cluster_views in per_cluster
        ]
        views.extend(view for pair in pairs[: VIEWS_PER_LABEL // 2] for view in pair)
    if len({row["item_id"] for row in views}) != len(views):
        raise ValueError("duplicate view item ID")
    crng("stage1-order").shuffle(views)
    return views


def exclude_heldout_marker_matches(views, heldout):
    """Reject near-duplicate panels at v3's threshold. Holdout genes only enter this check."""
    # With 15 unique genes on both sides, 0.8 Jaccard requires at least 14 in common.
    signature_size = next(n for n in range(N_SHOW + 1) if n / (2 * N_SHOW - n) >= NEAR_DUP_JACCARD)

    def signatures(row):
        genes = sorted(set(row["genes"]))
        if len(genes) != N_SHOW:
            raise ValueError(f"{row['item_id']}: expected {N_SHOW} unique marker genes")
        return combinations(genes, signature_size)

    heldout_index = {signature for row in heldout for signature in signatures(row)}
    return [row for row in views if not any(signature in heldout_index for signature in signatures(row))]


def load_views(items=ITEMS):
    views = build_views(load_train(items))
    heldout = (row for split in ("dev", "eval") for row in read_jsonl(items / f"{split}_items_all.jsonl"))
    return exclude_heldout_marker_matches(views, heldout)


def main():
    rows = load_views()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUTPUT / "views.jsonl", rows)
    print(f"Wrote {len(rows)} training views")


if __name__ == "__main__":
    main()
