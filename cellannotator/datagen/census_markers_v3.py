"""v3 Census pull: markers per (dataset, normalized cell type) against an ontology-unrelated reference.

How the pull works:
- Census labels are normalized first (eval/data/label_normalization.tsv). Cells whose labels normalize to
  the same term form one cluster, and is_a relations are read on the collapsed graph.
- Candidates are every dataset that passes the size and title filters, at most MAX_PER_COLLECTION per
  collection, with no tissue keyword. Only primary cells from tissue samples are read.
- The obs pre-screen is read in chunks of datasets and reduced at once to counts and subsample ids.

Order: the datasets listed in <keep_first.json> come first, then one dataset per collection, then a
second, then a third, collections in a fixed-seed order. Submission stops once TARGET datasets earlier in
the order have yielded or the time budget is spent, so the processed set is a prefix of the order plus
the few in flight.

Statistics per cluster: <=200 cells per label, labels with >=30 cells, Wilcoxon of the label against the
dataset's cells whose label is neither it nor an is_a relative (>=2 such labels, >=100 cells), padj<0.05,
logFC>1, pct>0.25, top 25 kept, cluster kept only with >=18 markers.

Usage: python -I census_markers_v3.py <out_dir> [target_yielding=300] [time_budget_min=150] [workers=6]
           [keep_first.json]
The pull behind the frozen items in eval/data used inputs/keep_first.json.
Resumable: datasets already in <out_dir>/datasets_status.jsonl are skipped, and the pre-screen is cached
in <out_dir>/prescreen.json.
"""
import hashlib
import json
import random
import re
import sys
import time
import zlib
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import cellxgene_census
import numpy as np
import pandas as pd
import scanpy as sc

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
import ontology as CL  # noqa: E402

CENSUS_VERSION = "2025-11-08"
MAX_CELLS, MIN_CELLS, N_MARKERS_KEEP, MIN_KEEP = 200, 30, 25, 18
MIN_REF_TYPES, MIN_REF_CELLS, MIN_TYPES = 2, 100, 3
SIZE_RANGE = (5_000, 500_000)
MAX_PER_COLLECTION = 3
CHUNK_CELLS = 2_000_000  # dataset cells per obs read of the pre-screen
N_BACKGROUND = 400
EXCLUDE_TITLE = r"mouse|murine|spatial|slide-seq|visium|organoid|xenium|merfish|cell line|ipsc|in vitro|macaque|zebrafish"
SPATIAL_ASSAY = r"slide-seq|visium|spatial|merfish|xenium|smfish|stereo|dbit"
OBS_FILTER = "is_primary_data == True and tissue_type == 'tissue'"


def stable_rng(*keys):
    return random.Random(zlib.crc32("|".join(keys).encode()))


def normalized_labels(raw):
    """Labels after normalization, same order; a label that is not a valid CL term is kept as it is."""
    m = {x: (CL.normalize(x) if CL.gold_status(x) == "ok" else x) for x in set(raw)}
    return np.array([m[x] for x in raw], dtype=object)


def candidates(ds, keep_first):
    """(dataset rows in processing order, stage counts): keep_first, then one more dataset per collection
    on each pass, up to MAX_PER_COLLECTION."""
    stages = {"census_datasets_all_organisms": len(ds)}
    ds = ds[ds.dataset_total_cell_count.between(*SIZE_RANGE)]
    stages[f"size_{SIZE_RANGE[0]}_{SIZE_RANGE[1]}"] = len(ds)
    ds = ds[~ds.dataset_title.str.lower().str.contains(EXCLUDE_TITLE)]
    stages["title_not_excluded"] = len(ds)
    stages["collections"] = int(ds.collection_id.nunique())
    ds = ds.sample(frac=1.0, random_state=0)  # fixed-seed order
    rows = {r.dataset_id: dict(dataset_id=r.dataset_id, dataset_title=r.dataset_title,
                               collection_id=r.collection_id, collection_name=r.collection_name,
                               dataset_total_cell_count=int(r.dataset_total_cell_count)) for r in ds.itertuples()}
    order = [d for d in keep_first if d in rows]
    stages["keep_first_listed"], stages["keep_first_passing_filters"] = len(keep_first), len(order)
    first = set(order)
    taken = Counter(rows[d]["collection_id"] for d in order)
    rest = {}
    for d, r in rows.items():
        if d not in first:
            rest.setdefault(r["collection_id"], []).append(d)
    for n_pass in range(1, MAX_PER_COLLECTION + 1):
        for coll, ids in rest.items():
            if ids and taken[coll] < n_pass:
                order.append(ids.pop(0))
                taken[coll] += 1
    stages[f"candidates_max{MAX_PER_COLLECTION}_per_collection"] = len(order)
    return [rows[d] for d in order], stages


def prescreen(hs, cands):
    """{dataset_id: {assay, n_cells, n_types, joinids}} over primary tissue cells with a CL label, read in
    chunks of datasets. joinids: <=MAX_CELLS cells of every normalized label with >=MIN_CELLS cells."""
    plan, chunk, n = {}, [], 0

    def flush():
        ids = [c["dataset_id"] for c in chunk]
        obs = hs.obs.read(value_filter=f"dataset_id in {ids} and {OBS_FILTER}",
                          column_names=["soma_joinid", "dataset_id", "cell_type_ontology_term_id", "assay"]
                          ).concat().to_pandas()
        obs["dataset_id"] = obs.dataset_id.astype(str)
        for did, g in obs.groupby("dataset_id"):
            g = g.sort_values("soma_joinid")
            assay = str(g.assay.astype(str).value_counts().index[0])
            g = g.assign(lab=normalized_labels(g.cell_type_ontology_term_id.astype(str).to_numpy()))
            g = g[g.lab.str.startswith("CL:")]
            parts = [x.sample(min(len(x), MAX_CELLS), random_state=0) for _, x in g.groupby("lab")
                     if len(x) >= MIN_CELLS]
            plan[did] = dict(assay=assay, n_cells=int(len(g)), n_types=len(parts),
                             joinids=[int(j) for p in parts for j in p.soma_joinid])

    for c in cands:
        chunk.append(c)
        n += c["dataset_total_cell_count"]
        if n >= CHUNK_CELLS:
            flush()
            chunk, n = [], 0
            print(f"pre-screen {len(plan)} datasets with cells so far", flush=True)
    if chunk:
        flush()
    return plan


def process(did, joinids, meta_d, assay):
    """Fetch one dataset's subsampled cells and compute markers per normalized label: (status, clusters)."""
    t1 = time.time()
    rec = dict(meta_d, n_cells_sub=len(joinids), assay=assay, drop=Counter(), n_clusters_kept=0,
               nested_in_naive_rest=0, n_raw_labels_merged=0)
    try:
        with cellxgene_census.open_soma(census_version=CENSUS_VERSION) as census:
            ad = cellxgene_census.get_anndata(census, "Homo sapiens", obs_coords=np.sort(np.asarray(joinids)),
                                              obs_column_names=["soma_joinid", "cell_type_ontology_term_id",
                                                                "cell_type", "tissue", "tissue_general"],
                                              var_column_names=["feature_id", "feature_name"])
    except Exception as e:  # network hiccup etc.: record and move on
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
        rec["drop"] = dict(rec["drop"])
        return rec, []
    ad.var_names = ad.var.feature_name.astype(str)
    ad.var_names_make_unique()
    keep = ~ad.var_names.str.match(r"^(MT-|RPL|RPS|ENSG|LINC|MALAT1|NEAT1)") & ~ad.var_names.str.contains(r"\.")
    ad = ad[:, keep].copy()
    sc.pp.filter_genes(ad, min_cells=10)
    sc.pp.normalize_total(ad, target_sum=1e4)
    sc.pp.log1p(ad)
    expressed = sorted(ad.var_names[np.asarray((ad.X > 0).sum(0)).ravel() >= 20])
    raw = ad.obs.cell_type_ontology_term_id.astype(str).to_numpy()
    ct = normalized_labels(raw)
    rec["n_raw_labels_merged"] = len(set(raw[raw != ct]))
    labels = sorted(set(ct))
    rec["n_types"] = len(labels)
    status = {L: CL.gold_status(L) for L in labels}
    clusters = []
    for L in labels:
        if status[L] != "ok":
            rec["drop"][f"gold_{status[L]}"] += 1
            continue
        ref_labels = [M for M in labels if M != L and status[M] == "ok" and not CL.related(L, M)]
        unknown = [M for M in labels if M != L and status[M] != "ok"]
        nested = [M for M in labels if M != L and status[M] == "ok" and CL.related(L, M)]
        if nested:
            rec["nested_in_naive_rest"] += 1
        n_ref = int(np.isin(ct, ref_labels).sum())
        if len(ref_labels) < MIN_REF_TYPES or n_ref < MIN_REF_CELLS:
            rec["drop"]["ref_too_small"] += 1
            continue
        mask = (ct == L) | np.isin(ct, ref_labels)
        sub = ad[mask].copy()
        sub.obs["grp"] = pd.Categorical(np.where(ct[mask] == L, "target", "ref"))
        sc.tl.rank_genes_groups(sub, "grp", groups=["target"], reference="ref", method="wilcoxon", pts=True)
        df = sc.get.rank_genes_groups_df(sub, group="target")
        df = df[(df.pvals_adj < 0.05) & (df.logfoldchanges > 1) & (df.pct_nz_group > 0.25)]
        markers = df.names.head(N_MARKERS_KEEP).tolist()
        if len(markers) < MIN_KEEP:
            rec["drop"][f"lt{MIN_KEEP}_markers"] += 1
            continue
        o = ad.obs[ct == L]
        mset = set(markers)
        nonmark = [x for x in expressed if x not in mset]
        clusters.append(dict(
            dataset_id=did, dataset_title=meta_d["dataset_title"], collection_id=meta_d["collection_id"],
            collection_name=meta_d["collection_name"],
            tissue=str(o.tissue.astype(str).value_counts().index[0]),
            tissue_general=str(o.tissue_general.astype(str).value_counts().index[0]),
            n_tissues=int(o.tissue.astype(str).nunique()),
            cl_id=L, cl_name=CL.label(L), source_cl_ids=dict(sorted(Counter(raw[ct == L].tolist()).items())),
            census_cell_type=str(o.cell_type.astype(str).value_counts().index[0]), n_cells=int(len(o)),
            n_ref_cells=n_ref, n_ref_types=len(ref_labels), excluded_related=nested, excluded_unknown=unknown,
            n_descendants=len(CL.descendants(L)), markers=markers, n_markers=len(markers),
            background=stable_rng(did, L).sample(nonmark, min(N_BACKGROUND, len(nonmark)))))
    rec["n_clusters_kept"] = len(clusters)
    rec["drop"] = dict(rec["drop"])
    rec["wall_s"] = round(time.time() - t1, 1)
    return rec, clusters


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    target = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    budget_s = 60 * float(sys.argv[3]) if len(sys.argv) > 3 else 150 * 60
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 6
    keep_first = json.load(open(sys.argv[5])) if len(sys.argv) > 5 else []
    t0 = time.time()
    status_f, clusters_f, pre_f = out / "datasets_status.jsonl", out / "clusters.jsonl", out / "prescreen.json"
    done = {json.loads(l)["dataset_id"]: json.loads(l) for l in open(status_f)} if status_f.exists() else {}

    census = cellxgene_census.open_soma(census_version=CENSUS_VERSION)
    ds = census["census_info"]["datasets"].read().concat().to_pandas()
    cands, stages = candidates(ds, keep_first)
    print(f"{len(cands)} candidate datasets from {len({c['collection_id'] for c in cands})} collections", flush=True)
    if pre_f.exists():
        plan = json.load(open(pre_f))
    else:
        plan = prescreen(census["census_data"]["homo_sapiens"], cands)
        json.dump(plan, open(pre_f, "w"))
    census.close()
    print(f"pre-screen done: {len(plan)} datasets with cells, {time.time()-t0:.0f}s", flush=True)

    meta = {c["dataset_id"]: c for c in cands}
    spatial = sorted(d for d, p in plan.items() if re.search(SPATIAL_ASSAY, p["assay"].lower()))
    order = [c["dataset_id"] for c in cands if c["dataset_id"] in plan and c["dataset_id"] not in set(spatial)
             and plan[c["dataset_id"]]["n_types"] >= MIN_TYPES]
    stages["with_primary_tissue_cl_cells"] = len(plan)
    stages["non_spatial"] = len(plan) - len(spatial)
    stages[f"prescreen_ge{MIN_TYPES}_types_ge{MIN_CELLS}_cells"] = len(order)
    json.dump(dict(census_version=CENSUS_VERSION, obo_data_version=CL.DATA_VERSION,
                   normalization_sha1=hashlib.sha1(CL.NORMALIZATION_TSV.read_bytes()).hexdigest(),
                   params=dict(MAX_CELLS=MAX_CELLS, MIN_CELLS=MIN_CELLS, N_MARKERS_KEEP=N_MARKERS_KEEP,
                               MIN_KEEP=MIN_KEEP, MIN_REF_TYPES=MIN_REF_TYPES, MIN_REF_CELLS=MIN_REF_CELLS,
                               MIN_TYPES=MIN_TYPES, SIZE_RANGE=SIZE_RANGE, MAX_PER_COLLECTION=MAX_PER_COLLECTION,
                               OBS_FILTER=OBS_FILTER, EXCLUDE_TITLE=EXCLUDE_TITLE, SPATIAL_ASSAY=SPATIAL_ASSAY,
                               target=target, workers=workers),
                   stages=stages, spatial_excluded=spatial, order=order, candidates=cands),
              open(out / "pull_plan.json", "w"), indent=1)
    print(json.dumps(stages), flush=True)

    index = {d: i for i, d in enumerate(order)}

    def n_yield_prefix(upto):
        return sum(done[d]["n_clusters_kept"] > 0 for d in order[:upto] if d in done)

    pos, running, stop_reason = 0, {}, None
    with ProcessPoolExecutor(workers) as ex:
        while True:
            while len(running) < workers and pos < len(order) and stop_reason is None:
                if n_yield_prefix(pos) >= target:
                    stop_reason = "target reached"
                    break
                if time.time() - t0 > budget_s:
                    stop_reason = "time budget reached"
                    break
                did = order[pos]
                pos += 1
                if did in done:
                    continue
                running[ex.submit(process, did, plan[did]["joinids"], meta[did], plan[did]["assay"])] = did
            if not running:
                break
            fin, _ = wait(running, return_when=FIRST_COMPLETED)
            for fu in fin:
                did = running.pop(fu)
                try:
                    rec, clusters = fu.result()
                except Exception as e:
                    rec, clusters = dict(meta[did], error=f"{type(e).__name__}: {e}"[:300], drop={},
                                         n_clusters_kept=0, nested_in_naive_rest=0, n_raw_labels_merged=0), []
                rec["order_index"] = index[did]
                done[did] = rec
                with open(clusters_f, "a") as f:
                    for c in clusters:
                        f.write(json.dumps(c) + "\n")
                with open(status_f, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"#{rec['order_index']:3d} {did[:8]} kept {rec['n_clusters_kept']:2d} merged "
                      f"{rec['n_raw_labels_merged']} drop={rec['drop']} err={rec.get('error')} {rec.get('wall_s')}s "
                      f"| yielding(prefix)={n_yield_prefix(pos)} elapsed={time.time()-t0:.0f}s", flush=True)
    print(json.dumps(dict(total_s=round(time.time() - t0, 1), stop_reason=stop_reason or "order exhausted",
                          processed=len(done), yielding=sum(r["n_clusters_kept"] > 0 for r in done.values()))),
          flush=True)


if __name__ == "__main__":
    main()
