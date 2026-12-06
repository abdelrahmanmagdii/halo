"""Free CellAnnotator baselines, graded like the model: tissue-majority over fine reference labels, and
marker-overlap kNN whose configuration is chosen by leave-one-collection-out (LOCO) on the reference alone.

Usage: python -I baselines.py --reference <knn_reference.jsonl> --items <items.jsonl> [--out_dir DIR]
Reference rows: dataset_id, collection_id, tissue_general, cl_id, fine, markers (ranked). LOCO queries are
the fine reference clusters with their first 15 markers. Writes <out_dir>/<baseline>.preds.jsonl (pred_id
rows) and <out_dir>/baselines.json; prints one JSON line per baseline, shaped like run_eval's last line.
"""
import argparse
import hashlib
import json
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grading  # noqa: E402
import ontology as CL  # noqa: E402

N_QUERY = 15
GRID = [(k, depth, restrict) for k in (1, 3, 5) for depth in (15, 25) for restrict in (False, True)]


def majority(labels):
    c = Counter(labels)
    return min(c.items(), key=lambda kv: (-kv[1], kv[0]))[0] if c else None


class TissueMajority:
    """Most frequent fine reference label of the item's tissue_general, else of the whole reference."""

    def __init__(self, ref):
        fine = [r for r in ref if r["fine"]]
        self.by_t = defaultdict(list)
        for r in fine:
            self.by_t[r["tissue_general"]].append(r["cl_id"])
        self.glob = majority([r["cl_id"] for r in fine])

    def predict(self, x):
        return majority(self.by_t[x["tissue_general"]]) or self.glob


class KNN:
    """Jaccard of the query genes with each reference cluster's top-`depth` markers; the k nearest vote with
    their similarity (ties: earlier neighbour). restrict: same tissue_general only, unless it has none."""

    def __init__(self, ref, k, depth, restrict):
        self.ref, self.k, self.restrict = ref, k, restrict
        self.sets = [set(r["markers"][:depth]) for r in ref]

    def predict(self, x):
        q = set(x["genes"])
        pool = range(len(self.ref))
        if self.restrict:
            pool = [i for i in pool if self.ref[i]["tissue_general"] == x["tissue_general"]] or pool
        sims = sorted(((len(q & self.sets[i]) / len(q | self.sets[i]), -i) for i in pool), reverse=True)[:self.k]
        votes, first = defaultdict(float), {}
        for rank, (s, negi) in enumerate(sims):
            lab = self.ref[-negi]["cl_id"]
            votes[lab] += s
            first.setdefault(lab, rank)
        return min(votes, key=lambda l: (-votes[l], first[l])) if votes else None


def loco_choice(ref):
    """(chosen config, {config: LOCO scores}). Queries: fine reference clusters, first N_QUERY markers, each
    answered by a KNN on the other collections. Best weighted accuracy, then exact, then grid order."""
    queries = [dict(r, genes=r["markers"][:N_QUERY], condition="clean") for r in ref if r["fine"]]
    if not queries:
        raise ValueError("the reference has no fine clusters to run leave-one-collection-out on")
    table = {}
    for cfg in GRID:
        preds = {}
        for coll in sorted({q["collection_id"] for q in queries}):
            m = KNN([r for r in ref if r["collection_id"] != coll], *cfg)
            for i, q in enumerate(queries):
                if q["collection_id"] == coll:
                    preds[i] = m.predict(q)
        mm, _ = grading.metrics(queries, [preds[i] for i in range(len(queries))], n_boot=0)
        table[cfg] = dict(weighted=mm["all"]["weighted"], exact=mm["all"]["exact"], n=mm["all"]["n"])
    chosen = max(GRID, key=lambda g: (table[g]["weighted"], table[g]["exact"], -GRID.index(g)))
    return chosen, table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, default=Path(tempfile.gettempdir()) / "cellannotator_eval" / "baselines")
    a = ap.parse_args()
    ref = grading.read_jsonl(a.reference)
    items = grading.read_jsonl(a.items)
    items_sha1 = hashlib.sha1(a.items.read_bytes()).hexdigest()
    chosen, table = loco_choice(ref)
    models = {"tissue_majority_fine": TissueMajority(ref), "knn_loco": KNN(ref, *chosen)}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    out = dict(knn_grid="(k, reference_marker_depth, tissue_restricted)", knn_chosen=list(chosen),
               knn_loco={str(list(g)): v for g, v in table.items()}, n_reference=len(ref),
               n_reference_fine=sum(r["fine"] for r in ref), items=str(a.items), items_sha1=items_sha1, results={})
    lines = []
    for name, model in models.items():
        rows = [dict(item_id=x["item_id"], pred_id=p, pred_name=CL.label(p))
                for x, p in zip(items, (model.predict(x) for x in items))]
        with open(a.out_dir / f"{name}.preds.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        m = grading.grade_predictions(rows, items)["metrics"]
        out["results"][name] = m
        lines.append(dict(grading.headline(m["all"]), seed=0, model=name, complete=True, items_sha1=items_sha1))
    with open(a.out_dir / "baselines.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"kNN chosen by LOCO: {chosen}; outputs in {a.out_dir}", file=sys.stderr)
    for line in lines:
        print(json.dumps(line))


if __name__ == "__main__":
    main()
