"""CellAnnotator grading: per-condition metrics with a collection-clustered bootstrap, paired gaps between two
methods, and column-checked grading of prediction files. Gold labels are read only from the items.

Usage: python -I grading.py <predictions.jsonl> <items.jsonl> [--pred-field pred_id|cl_id] [--out out.json]
--pred-field pred_id (default): rows are {"item_id", "pred_id", "pred_name", ...}. A row may also carry
"cl_id"; it is then the gold label and must equal the item's gold, or grading stops.
--pred-field cl_id: blind answer files only ({"item_id", "cl_id", "cell_type"}, "cl_id" = the model's answer).
Refused if any row looks like a run record (has "pred_id", "grade" or "gold_in_tool_results").
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ontology as CL  # noqa: E402

PRED_FIELDS = {"pred_id": "pred_name", "cl_id": "cell_type"}  # prediction column -> its label column
RUN_RECORD_KEYS = ("pred_id", "grade", "gold_in_tool_results")  # in such rows "cl_id" is the gold label


def _weight(gold, pred):
    return CL.WEIGHT.get(CL.grade(gold, pred), 0.0)


def _cluster_boot(groups, n_boot, seed):
    """Percentile 95% CI of sum/len over all values, resampling the groups (lists of values) with replacement."""
    if not n_boot:
        return None
    rng, boots = random.Random(seed), []
    for _ in range(n_boot):
        samp = [groups[rng.randrange(len(groups))] for _ in groups]
        boots.append(sum(sum(s) for s in samp) / sum(len(s) for s in samp))
    boots.sort()
    return [boots[int(0.025 * n_boot)], boots[max(int(0.975 * n_boot) - 1, 0)]]


def _by_collection(items, idx, values):
    groups = defaultdict(list)
    for i, v in zip(idx, values):
        groups[items[i]["collection_id"]].append(v)
    return [groups[k] for k in sorted(groups)]


def metrics(items, preds, n_boot=2000, seed=0):
    """items: dicts with cl_id, condition, collection_id; preds: predicted CL ids (or None), same order.
    Returns ({all|clean|noisy: metrics}, grades). weighted_ci95 resamples collections (None if n_boot=0)."""
    if len(items) != len(preds):
        raise ValueError(f"{len(items)} items but {len(preds)} predictions")
    grades = [CL.grade(x["cl_id"], p) for x, p in zip(items, preds)]
    out = {}
    for cond in ("all", "clean", "noisy"):
        idx = [i for i, x in enumerate(items) if cond == "all" or x["condition"] == cond]
        if not idx:
            continue
        n, c = len(idx), Counter(grades[i] for i in idx)
        w = [CL.WEIGHT.get(grades[i], 0.0) for i in idx]
        groups = _by_collection(items, idx, w)
        out[cond] = dict(n=n, n_collections=len(groups), exact=c["exact"] / n, weighted=sum(w) / n,
                         weighted_ci95=_cluster_boot(groups, n_boot, seed),
                         on_lineage=sum(c[k] for k in CL.ON_LINEAGE) / n, wrong_branch=c["wrong_branch"] / n,
                         invalid_or_none=c["invalid_or_none"] / n, counts={k: c[k] for k in CL.CATS})
    return out, grades


def paired_gap(items, preds_a, preds_b, n_boot=2000, seed=0):
    """Mean per-item weighted score of a minus b, with a 95% CI from resampling collections (same draw for
    both sides, since the per-item difference is resampled)."""
    if not (len(items) == len(preds_a) == len(preds_b)) or not items:
        raise ValueError("paired_gap needs non-empty items and two prediction lists of the same length")
    d = [_weight(x["cl_id"], a) - _weight(x["cl_id"], b) for x, a, b in zip(items, preds_a, preds_b)]
    groups = _by_collection(items, range(len(items)), d)
    return dict(n=len(items), n_collections=len(groups), gap=sum(d) / len(d), ci95=_cluster_boot(groups, n_boot, seed))


def headline(m_all):
    """The judged summary fields of a metrics()['all'] block."""
    return dict(metric="weighted_accuracy", value=m_all["weighted"], exact=m_all["exact"],
                on_lineage=m_all["on_lineage"], wrong_branch=m_all["wrong_branch"],
                invalid_or_none=m_all["invalid_or_none"], n=m_all["n"], ci95=m_all["weighted_ci95"])


def check_columns(rows, gold, pred_field):
    """Raise ValueError unless every row keeps the prediction apart from the gold label.
    rows: item_id -> row; gold: item_id -> gold CL id."""
    if pred_field not in PRED_FIELDS:
        raise ValueError(f"pred_field must be one of {sorted(PRED_FIELDS)}, got {pred_field!r}")
    for iid, r in rows.items():
        if pred_field == "cl_id":
            bad = [k for k in RUN_RECORD_KEYS if k in r]
            if bad:
                raise ValueError(f"row {iid!r} has {bad}: this is a run record whose 'cl_id' is the GOLD label, "
                                 "not a blind answer file. Grade it with the default --pred-field pred_id.")
            continue
        if "pred_id" not in r:
            raise ValueError(f"row {iid!r} has no 'pred_id' column. Predictions are read only from 'pred_id'; "
                             "for a blind answer file whose 'cl_id' is the model's answer, pass --pred-field cl_id.")
        if "cl_id" in r and iid in gold and r["cl_id"] != gold[iid]:
            raise ValueError(f"row {iid!r}: 'cl_id' {r['cl_id']!r} differs from the item's gold {gold[iid]!r}. "
                             "With --pred-field pred_id a 'cl_id' column must be the gold label.")


def grade_predictions(pred_rows, items, pred_field="pred_id", n_boot=2000, seed=0):
    """Grade prediction rows against items (the only source of gold). Raises ValueError on a column-separation
    violation, a duplicated item_id, or a row that records a run error (a failed call is not a wrong answer).
    Items without a prediction row count as invalid_or_none."""
    by_id = {}
    for r in pred_rows:
        if r["item_id"] in by_id:
            raise ValueError(f"item_id {r['item_id']!r} has more than one prediction row")
        if r.get("error"):
            raise ValueError(f"row {r['item_id']!r} records a run error ({r['error']!r}); rerun it before grading")
        by_id[r["item_id"]] = r
    check_columns(by_id, {x["item_id"]: x["cl_id"] for x in items}, pred_field)
    item_ids = {x["item_id"] for x in items}
    preds = [by_id.get(x["item_id"], {}).get(pred_field) for x in items]
    preds = [p.strip().replace("_", ":") if isinstance(p, str) else None for p in preds]
    m, grades = metrics(items, preds, n_boot, seed)
    return dict(metrics=m, n_items=len(items), n_predictions=sum(x["item_id"] in by_id for x in items),
                unknown_item_ids=sorted(i for i in by_id if i not in item_ids),
                per_item=[dict(item_id=x["item_id"], condition=x["condition"], gold_id=x["cl_id"], pred_id=p, grade=g)
                          for x, p, g in zip(items, preds, grades)])


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions")
    ap.add_argument("items")
    ap.add_argument("--pred-field", default="pred_id", choices=sorted(PRED_FIELDS))
    ap.add_argument("--out")
    a = ap.parse_args()
    try:
        res = grade_predictions(read_jsonl(a.predictions), read_jsonl(a.items), a.pred_field)
    except ValueError as e:
        raise SystemExit(f"refusing to grade {a.predictions}: {e}")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
    for cond, m in res["metrics"].items():
        print(f"{cond:5} n={m['n']:4d} exact={m['exact']:.1%} weighted={m['weighted']:.1%} "
              f"[{m['weighted_ci95'][0]:.1%}-{m['weighted_ci95'][1]:.1%}] on_lineage={m['on_lineage']:.1%} "
              f"wrong_branch={m['wrong_branch']:.1%} invalid={m['invalid_or_none']:.1%}")
    print(json.dumps(dict(headline(res["metrics"]["all"]), n_predictions=res["n_predictions"],
                          unknown_item_ids=len(res["unknown_item_ids"]))))


if __name__ == "__main__":
    main()
