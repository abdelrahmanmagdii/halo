"""v3 split and items from a census_markers_v3 pull: three-way split by collection, fine-gold eval/dev items
with near-duplicates of train removed, opaque item ids, and the kNN reference.

Usage: python -I build_items_v3.py <census_dir> <out_dir> <v2_split.json>
<v2_split.json> is the earlier 40-dataset split; the frozen items in eval/data used inputs/first_split.json.
Uses only datasets of the longest prefix of pull_plan.json["order"] whose every dataset has a status row.
Collections of v2 eval (train) datasets stay eval (train). New collections, in a seed-0 order, fill eval to
~25% of datasets, then dev to ~10%, the rest train; one enters eval or dev only if, afterwards, every
tissue_general of eval and dev is still present in train. Refuses to overwrite any of its output files.
"""
import hashlib
import json
import random
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
import ontology as CL  # noqa: E402

N_SHOW, N_NOISE, FINE_MAX_DESC, NEAR_DUP_JACCARD, SEED = 15, 3, 20, 0.8, 0
SHARE = {"eval": 0.25, "dev": 0.10}
N_PICK = {"eval": 300, "dev": 150}
OUTPUTS = ("split.json", "eval_items_all.jsonl", "dev_items_all.jsonl", "eval_items.jsonl", "dev_items.jsonl",
           "train_clusters.jsonl", "knn_reference.jsonl", "build_stats.json")
REF_KEYS = ("dataset_id", "collection_id", "tissue_general", "cl_id", "fine", "markers")


def crng(*keys):
    return random.Random(zlib.crc32("|".join(keys).encode()))


def item_id(c, condition):
    return hashlib.sha1(f"{c['dataset_id']}|{c['cl_id']}|{condition}".encode()).hexdigest()[:16]


def make_items(c):
    """[clean, noisy]: clean = markers[:15]; noisy = markers[3:18] with 3 seeded positions replaced in place by
    background genes."""
    base = {k: c[k] for k in ("tissue", "cl_id", "cl_name", "dataset_id", "collection_id", "tissue_general",
                              "n_cells", "source_cl_ids")}
    noisy = c["markers"][N_NOISE:N_NOISE + N_SHOW]
    if len(noisy) != N_SHOW:
        raise ValueError(f"{c['dataset_id']}|{c['cl_id']}: {c['n_markers']} markers, need {N_NOISE + N_SHOW}")
    rng = crng("noise", c["dataset_id"], c["cl_id"])
    pool = [g for g in c["background"] if g not in set(c["markers"])]
    pos = sorted(rng.sample(range(N_SHOW), N_NOISE))
    for p, g in zip(pos, rng.sample(pool, N_NOISE)):
        noisy[p] = g
    return [dict(item_id=item_id(c, "clean"), genes=c["markers"][:N_SHOW], condition="clean", **base),
            dict(item_id=item_id(c, "noisy"), genes=noisy, condition="noisy", **base, noise_positions=pos)]


def pick(clusters, n):
    """Up to n items, one per cluster: round-robin over datasets in a seeded order (clusters seeded-shuffled
    within each dataset), alternating clean and noisy."""
    by_ds = defaultdict(list)
    for c in clusters:
        by_ds[c["dataset_id"]].append(c)
    rng = random.Random(SEED)
    order = sorted(by_ds)
    rng.shuffle(order)
    for d in order:
        by_ds[d].sort(key=lambda c: c["cl_id"])
        rng.shuffle(by_ds[d])
    picked = []
    while len(picked) < n and any(by_ds[d] for d in order):
        for d in order:
            if by_ds[d] and len(picked) < n:
                picked.append(by_ds[d].pop(0))
    return [make_items(c)[i % 2] for i, c in enumerate(picked)]


def split_collections(coll_ds, ds_tissues, v2_eval, v2_train, ds_coll):
    """{collection: 'eval'|'dev'|'train'} and the v2 collections forced into eval or train."""
    split = {}
    for name, v2 in (("eval", v2_eval), ("train", v2_train)):
        for d in v2:
            k = ds_coll.get(d)
            if k in coll_ds:
                if split.setdefault(k, name) != name:
                    raise ValueError(f"collection {k} holds both v2 eval and v2 train datasets")
    n_ds = sum(map(len, coll_ds.values()))
    target = {s: round(SHARE[s] * n_ds) for s in SHARE}
    tissues = {k: {t for d in ds for t in ds_tissues[d]} for k, ds in coll_ds.items()}

    def size(s):
        return sum(len(coll_ds[k]) for k, v in split.items() if v == s)

    def uncovered():  # eval/dev tissues absent from train (undecided collections count as train)
        held = {t for k, v in split.items() if v != "train" for t in tissues[k]}
        return held - {t for k in coll_ds if split.get(k, "train") == "train" for t in tissues[k]}

    new = sorted(k for k in coll_ds if k not in split)
    random.Random(SEED).shuffle(new)
    forced = sorted(split)
    for s in ("eval", "dev"):
        for k in new:
            if k in split or size(s) + len(coll_ds[k]) > target[s]:
                continue
            before = uncovered()
            split[k] = s
            after = uncovered()
            if after - before or tissues[k] & after:
                del split[k]
    for k in new:
        split.setdefault(k, "train")
    return split, forced, target


def near_duplicates(holdout, train):
    """(kept clusters, dropped pairs): a holdout cluster is dropped if its top-15 marker set has Jaccard >= 0.8
    with any train cluster's, or its 15-gene list equals one; every such pair is recorded."""
    tr = [(c, set(c["markers"][:N_SHOW])) for c in train]
    kept, pairs = [], []
    for c in holdout:
        top = c["markers"][:N_SHOW]
        s, n0 = set(top), len(pairs)
        for t, ts in tr:
            j, same = len(s & ts) / len(s | ts), t["markers"][:N_SHOW] == top
            if j >= NEAR_DUP_JACCARD or same:
                pairs.append(dict(holdout=f"{c['dataset_id']}|{c['cl_id']}", train=f"{t['dataset_id']}|{t['cl_id']}",
                                  jaccard=round(j, 3), identical_list=same, same_label=t["cl_id"] == c["cl_id"]))
        if len(pairs) == n0:
            kept.append(c)
    return kept, pairs


def read_jsonl(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def main():
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    cdir, out, v2_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    existing = [f for f in OUTPUTS if (out / f).exists()]
    if existing:
        raise SystemExit(f"{out} already holds {existing}; outputs are frozen once written")
    plan = json.loads((cdir / "pull_plan.json").read_text())
    order, ds_coll = plan["order"], {c["dataset_id"]: c["collection_id"] for c in plan["candidates"]}
    status = {}
    for s in read_jsonl(cdir / "datasets_status.jsonl"):
        if s["dataset_id"] in status:
            raise ValueError(f"dataset {s['dataset_id']} has two status rows")
        status[s["dataset_id"]] = s
    n_prefix = next((i for i, d in enumerate(order) if d not in status), len(order))
    prefix = order[:n_prefix]
    errors = {d: status[d]["error"] for d in prefix if "error" in status[d]}
    yielding = {d for d in prefix if status[d]["n_clusters_kept"] > 0}
    cs_all = read_jsonl(cdir / "clusters.jsonl")
    cs = [c for c in cs_all if c["dataset_id"] in yielding]
    per_ds = Counter(c["dataset_id"] for c in cs)
    for d in yielding:
        if per_ds[d] != status[d]["n_clusters_kept"]:
            raise ValueError(f"{d}: {per_ds[d]} cluster rows but status says {status[d]['n_clusters_kept']}")
    for c in cs:
        if not CL.is_valid(c["cl_id"]) or CL.normalize(c["cl_id"]) != c["cl_id"]:
            raise ValueError(f"{c['dataset_id']}|{c['cl_id']}: gold is not a valid normalized CL term")
        if len(CL.descendants(c["cl_id"])) != c["n_descendants"]:
            raise ValueError(f"{c['dataset_id']}|{c['cl_id']}: n_descendants {c['n_descendants']} != "
                             f"{len(CL.descendants(c['cl_id']))} on the current collapsed graph")
        if c["collection_id"] != ds_coll[c["dataset_id"]]:
            raise ValueError(f"{c['dataset_id']}: collection differs between clusters and pull plan")

    ds_tissues, coll_ds = defaultdict(set), defaultdict(set)
    for c in cs:
        ds_tissues[c["dataset_id"]].add(c["tissue_general"])
        coll_ds[c["collection_id"]].add(c["dataset_id"])
    v2 = json.loads(v2_path.read_text())
    v2_eval, v2_train = set(v2["eval_datasets"]), set(v2["train_datasets"])
    if v2_eval & v2_train:
        raise ValueError(f"{v2_path}: datasets in both v2 eval and v2 train")
    coll_split, forced, target = split_collections(coll_ds, ds_tissues, v2_eval, v2_train, ds_coll)
    ds_split = {d: s for k, s in coll_split.items() for d in coll_ds[k]}
    by_split = {s: [c for c in cs if ds_split[c["dataset_id"]] == s] for s in ("eval", "dev", "train")}
    colls = {s: {c["collection_id"] for c in by_split[s]} for s in by_split}
    if colls["eval"] & colls["dev"] or colls["eval"] & colls["train"] or colls["dev"] & colls["train"]:
        raise AssertionError("a collection is in two splits")
    if any(ds_split[d] != "eval" for d in v2_eval & yielding) or \
            any(ds_split[d] != "train" for d in v2_train & yielding):
        raise AssertionError("a v2 dataset changed split")
    train = [dict(c, fine=len(CL.descendants(c["cl_id"])) < FINE_MAX_DESC) for c in by_split["train"]]
    fine = {s: [c for c in by_split[s] if len(CL.descendants(c["cl_id"])) < FINE_MAX_DESC] for s in ("eval", "dev")}
    kept, dup_pairs = {}, {}
    for s in ("eval", "dev"):
        kept[s], dup_pairs[s] = near_duplicates(fine[s], by_split["train"])
    items_all = {s: [it for c in kept[s] for it in make_items(c)] for s in ("eval", "dev")}
    picked = {s: pick(kept[s], N_PICK[s]) for s in ("eval", "dev")}
    ids = [x["item_id"] for s in ("eval", "dev") for x in items_all[s]]
    assert len(ids) == len(set(ids)), "item_id collision"

    out.mkdir(parents=True, exist_ok=True)
    for s in ("eval", "dev"):
        write_jsonl(out / f"{s}_items_all.jsonl", items_all[s])
        write_jsonl(out / f"{s}_items.jsonl", picked[s])
    write_jsonl(out / "train_clusters.jsonl", train)
    write_jsonl(out / "knn_reference.jsonl", [{k: c[k] for k in REF_KEYS} for c in train])

    train_labels = {c["cl_id"] for c in train}
    tissues = {s: sorted({c["tissue_general"] for c in by_split[s]}) for s in by_split}
    split_stats = {}
    for s in ("eval", "dev", "train"):
        ds = {d for d, v in ds_split.items() if v == s}
        split_stats[s] = dict(n_collections=sum(v == s for v in coll_split.values()), n_datasets=len(ds),
                              n_clusters=len(by_split[s]), tissues=tissues[s])
    for s in ("eval", "dev"):
        gold = {c["cl_id"] for c in kept[s]}
        split_stats[s].update(
            target_datasets=target[s], n_clusters_fine=len(fine[s]),
            n_clusters_dropped_coarse=len(by_split[s]) - len(fine[s]),
            n_clusters_dropped_near_duplicate=len(fine[s]) - len(kept[s]), n_near_duplicate_pairs=len(dup_pairs[s]),
            n_clusters_kept=len(kept[s]), n_items_all=len(items_all[s]), n_items_picked=len(picked[s]),
            picked_conditions=dict(Counter(x["condition"] for x in picked[s])),
            picked_datasets=len({x["dataset_id"] for x in picked[s]}),
            tissues_without_train=sorted(set(tissues[s]) - set(tissues["train"])),
            distinct_gold=len(gold), distinct_gold_in_train=len(gold & train_labels),
            clusters_gold_in_train=sum(c["cl_id"] in train_labels for c in kept[s]))
    split_stats["train"].update(n_clusters_fine=sum(c["fine"] for c in train), distinct_labels=len(train_labels))
    stats = dict(
        n_order=len(order), n_status_rows=len(status), n_prefix_fully_processed=n_prefix,
        n_processed_beyond_prefix_discarded=len(status) - n_prefix, n_datasets_error=len(errors),
        datasets_error=errors, n_datasets_yielding=len(yielding), n_collections_yielding=len(coll_ds),
        n_cluster_rows_total=len(cs_all), n_clusters=len(cs),
        n_clusters_from_merged_labels=sum(any(k != c["cl_id"] for k in c["source_cl_ids"]) for c in cs),
        n_clusters_multiple_source_labels=sum(len(c["source_cl_ids"]) > 1 for c in cs),
        v2_eval_datasets_yielding=len(v2_eval & yielding), v2_train_datasets_yielding=len(v2_train & yielding),
        v2_datasets_not_in_pull_plan=len((v2_eval | v2_train) - set(ds_coll)), v2_collections_forced=len(forced),
        splits=split_stats)
    split = dict(seed=SEED, collections={s: sorted(k for k, v in coll_split.items() if v == s)
                                         for s in ("eval", "dev", "train")},
                 datasets={s: sorted(d for d, v in ds_split.items() if v == s) for s in ("eval", "dev", "train")},
                 v2_forced_collections=forced, near_duplicate_pairs=dup_pairs)
    with open(out / "split.json", "w", encoding="utf-8") as f:
        json.dump(split, f, indent=1)
    with open(out / "build_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
