"""Build and audit the collection-disjoint Stage 1 v2 data and GRPO pool."""

import argparse
import fcntl
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from functools import cache
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from ..eval import run_eval
from ..eval.run_eval import CL, TOOL_RESULT_CHARS, TOOL_SPECS, TOOLS, load_items, run_tool
from .anchors import HERMES, anchor_sources
from .llm_client import MODEL, BasetenClient, SpendLimit, TemporaryAPIError
from .sft_rows import TOKENIZER, HarmonyVerifier, assemble, assistant_rows, audit_leakage
from .sft_views import (
    ITEMS,
    OUTPUT,
    REPO,
    cluster_id,
    exclude_heldout_marker_matches,
    load_views,
    make_items,
    read_jsonl,
    validate_split,
    write_jsonl,
)
from .teacher_justifications import (
    MARKER_TAG,
    V2_TEACHER_REVISION,
    analysis_error,
    execute,
    first_note_error,
    generate,
    invalid_backticks,
    make_v2_trajectory,
    name_pattern,
    noise_mentions,
    note_format_error,
    parse_draft,
    real_miss_note_error,
    stage1_messages,
    visible_candidates,
    visible_cl_ids,
)
from .trajectory_judge import JUDGE_MODEL, PROMPT_SHA256, judge_trajectory, model_attribution

OUT = OUTPUT / "v2"
STATE = OUT / ".work"
DRY_RUN_NAME = "dry_run_6.json"
HARVEST = OUT / "real_miss"
GRPO = OUTPUT.parent / "grpo/grpo_pool_items.jsonl"
APPROVED_GRPO_SHA256 = "8e186daec1dd98339ef02c89d8dcfca1d9784686d929173b8db3dddb2fff2a5c"
SEED = 42
GRPO_DATASETS = range(15, 20)
GRPO_CLUSTERS = range(300, 401)
GRPO_VIEWS = 700
MAX_LOST_LABELS = 5
PARENT_TARGET = 400
ROUND8_TRAIN_SHA256 = "ddb54952aa4e916f6d173fafeb90e1124b082995814ee7c44e7f1294472b60a3"
PARENT_HOLD = {
    "item_id": "7e24cccfb72881fc",
    "reason": "Manual review, Dec 7: its first note describes a secretory program and then proposes a naive B cell search.",
}
FIXED_PARENT_COUNT = 290
CLEANUP_MAX_PAID_VIEWS = 300
PARENT_PRIOR_NOTE_REFERENCE = re.compile(
    r"\b(?:earlier|previous(?:ly)?|initial(?:ly)?|originally|"
    r"as\s+(?:(?:i|we)\s+)?(?:noted|mentioned|stated|discussed)|"
    r"(?:my|our)\s+(?:hypothesis|reasoning|analysis|first\s+note))\b",
    re.I,
)
REUSE_CLEANUP_REASONS = (
    "trajectory_query_swapped",
    "draft_query_swapped",
    "draft_invalid_backticks",
    "draft_omits_query",
)
KINDS = ("single", "retry", "parent")
GENERIC = {
    "CL:0000000",
    "CL:0000003",
    "CL:0000255",
    "CL:0000548",
    "CL:0002371",
    "CL:0000010",
    "CL:0000225",
    "CL:0001034",
    "CL:0002242",
}
UNRELATED_SIBLING_PARENTS = {"CL:0000066", "CL:0002320", "CL:0000988"}
NON_MAMMALIAN = re.compile(
    r"\b(?:caenorhabditis|drosophila|danio|zebrafish|xenopus|nematode|insect|avian|chicken|"
    r"lamprey|teleost|amphibian|tunicate|dictyostelium|mollusc|cnidarian|crustacean|"
    r"c\.\s*elegans)\b",
    re.I,
)
HOLDOUT_FILES = tuple(f"{split}_items{suffix}.jsonl" for split in ("dev", "eval") for suffix in ("", "_all"))
FIELDS = {
    "collections": lambda row: row["collection_id"],
    "datasets": lambda row: row["dataset_id"],
    "clusters": cluster_id,
    "item_ids": lambda row: row["item_id"],
}


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def can_complete(remaining, datasets_needed, clusters_selected):
    """Check whether a remaining subset can hit both GRPO size ranges."""
    lower = max(0, GRPO_CLUSTERS.start - clusters_selected)
    upper = GRPO_CLUSTERS.stop - 1 - clusters_selected
    if datasets_needed < 0 or upper < 0:
        return False
    # For each dataset budget, bit i denotes an attainable total of i clusters.
    reachable = [1] + [0] * datasets_needed
    mask = (1 << (upper + 1)) - 1
    for datasets, clusters in remaining:
        for n in range(datasets_needed, datasets - 1, -1):
            reachable[n] |= (reachable[n - datasets] << clusters) & mask
    return bool(reachable[datasets_needed] >> lower)


def partition(train, views):
    """Greedily move whole collections while preserving labels in the frozen SFT views."""
    groups = defaultdict(list)
    for row in train:
        groups[row["collection_id"]].append(row)
    labels = defaultdict(set)
    for view in views:
        labels[view["collection_id"]].add(view["cl_id"])
    label_counts = Counter(label for group_labels in labels.values() for label in group_labels)
    sizes = sorted(map(len, groups.values()))
    small, medium = (sizes[len(sizes) * q // 3] for q in (1, 2))
    strata = Counter()
    collections = {}
    for cid, clusters in sorted(groups.items()):
        tissues = Counter(row["tissue_general"] for row in clusters)
        tissue = min(tissues, key=lambda name: (-tissues[name], name))
        size = len(clusters)
        band = "small" if size <= small else "medium" if size <= medium else "large"
        weight = len({row["dataset_id"] for row in clusters})
        strata[tissue, band] += weight
        collections[cid] = (weight, size, (tissue, band))

    order = list(collections)
    random.Random(SEED).shuffle(order)
    total = sum(strata.values())

    def choose(target, budget):
        remaining = dict.fromkeys(order)
        if not can_complete((collections[cid][:2] for cid in remaining), target, 0):
            return None
        coverage = label_counts.copy()
        selected, by_stratum = set(), Counter()
        needed, cluster_count = target, 0
        expected = {stratum: weight * target / total for stratum, weight in strata.items()}
        while needed:
            losses = {cid: sum(coverage[label] == 1 for label in labels[cid]) for cid in remaining}

            def priority(cid, losses=losses):
                weight, _, stratum = collections[cid]
                deviation = by_stratum[stratum] - expected[stratum]
                penalty = ((deviation + weight) ** 2 - deviation**2) / strata[stratum]
                return losses[cid], penalty

            feasible_loss = (cid for cid in remaining if losses[cid] <= budget)
            for cid in sorted(feasible_loss, key=priority):
                remaining_budget = budget - losses[cid]
                weight, size, stratum = collections[cid]
                # Moving this collection also makes any shared labels currently
                # covered by exactly two collections exclusive to the other one.
                at_risk = {label for label in labels[cid] if coverage[label] == 2}
                rest = (
                    collections[other][:2]
                    for other in remaining
                    if other != cid and losses[other] + len(at_risk & labels[other]) <= remaining_budget
                )
                if can_complete(rest, needed - weight, cluster_count + size):
                    break
            else:
                return None
            selected.add(cid)
            del remaining[cid]
            coverage.subtract(labels[cid])
            budget = remaining_budget
            by_stratum[stratum] += weight
            needed -= weight
            cluster_count += size

        lost = sum(count == 0 for count in coverage.values())
        balance = sum((by_stratum[key] - expected[key]) ** 2 / weight for key, weight in strata.items())
        return (lost, balance / target, abs(target - 17)), selected, by_stratum

    for budget in (*range(MAX_LOST_LABELS + 1), len(label_counts)):
        candidates = [result for target in GRPO_DATASETS if (result := choose(target, budget)) is not None]
        if candidates:
            break
    if not candidates:
        raise ValueError("no whole-collection split fits 15–19 datasets and 600–800 GRPO views")
    _, grpo, by_stratum = min(candidates, key=lambda candidate: candidate[0])
    return (
        set(groups) - grpo,
        grpo,
        [
            {"tissue": tissue, "size": band, "datasets": weight, "grpo_datasets": by_stratum[tissue, band]}
            for (tissue, band), weight in sorted(strata.items())
        ],
    )


def identities(rows, *, with_items=True):
    return {label: {key(row) for row in rows} for label, key in FIELDS.items() if with_items or label != "item_ids"}


def audit_disjoint(groups):
    report = {}
    for left, right in combinations(groups, 2):
        report[f"{left}:{right}"] = {
            field: len(values & groups[right][field]) for field, values in groups[left].items()
        }
    if any(count for pair in report.values() for count in pair.values()):
        raise ValueError(f"split overlap: {report}")
    return report


def grpo_views(clusters, frozen, schemas):
    fine = sorted((row for row in clusters if row["fine"]), key=cluster_id)
    by_id = {row["item_id"]: row for row in frozen}
    # Preserve the original pair for every fine cluster, then sample additional
    # frozen variants round-robin across the clusters for each condition.
    base = [by_id[item["item_id"]] for cluster in fine for item in make_items(cluster)]
    base_ids = {row["item_id"] for row in base}
    variants = defaultdict(list)
    for row in frozen:
        if row["item_id"] not in base_ids:
            variants[cluster_id(row), row["condition"]].append(row)
    rng = random.Random(SEED)
    clusters_in_order = [cluster_id(row) for row in fine]
    rng.shuffle(clusters_in_order)
    for condition in ("clean", "noisy"):
        extras = [variants[key, condition] for key in clusters_in_order]
        limit = GRPO_VIEWS // 2 - len(fine)
        extra_rows = [rows[index] for index in range(max(map(len, extras))) for rows in extras if len(rows) > index]
        if not 0 <= limit <= len(extra_rows):
            raise ValueError("insufficient frozen fine GRPO variants for a balanced pool")
        base.extend(extra_rows[:limit])
    return [{key: value for key, value in row.items() if key in schemas[row["condition"]]} for row in base]


def split_data():
    manifest = json.loads((ITEMS / "split.json").read_text())
    train = read_jsonl(ITEMS / "train_clusters.jsonl")
    holdouts = {name: read_jsonl(ITEMS / name) for name in HOLDOUT_FILES}
    validate_split(manifest, train, {split: holdouts[f"{split}_items_all.jsonl"] for split in ("dev", "eval")})
    train_ids = identities(train, with_items=False)
    if len(train_ids["datasets"]) != 154 or any(
        train_ids[field] != set(manifest[field]["train"]) for field in ("collections", "datasets")
    ):
        raise ValueError("training identity disagrees with the frozen v3 manifest")
    frozen_views = read_jsonl(OUTPUT / "views.jsonl")
    if frozen_views != load_views():
        raise ValueError("frozen views.jsonl differs from regenerated Stage 1 views")
    sft, grpo, strata = partition(train, frozen_views)
    split_clusters = {
        "sft": [row for row in train if row["collection_id"] in sft],
        "grpo": [row for row in train if row["collection_id"] in grpo],
    }
    sft_views = [row for row in frozen_views if row["collection_id"] in sft]
    schemas = {row["condition"]: set(row) for row in holdouts["dev_items.jsonl"]}
    grpo_items = grpo_views(
        split_clusters["grpo"], [row for row in frozen_views if row["collection_id"] in grpo], schemas
    )
    grpo_marker_overlap = {
        split: len(grpo_items) - len(exclude_heldout_marker_matches(grpo_items, holdouts[f"{split}_items_all.jsonl"]))
        for split in ("dev", "eval")
    }
    if any(grpo_marker_overlap.values()):
        raise ValueError(f"GRPO markers overlap a held-out panel: {grpo_marker_overlap}")
    if any(set(row) != schemas[row["condition"]] for row in grpo_items):
        raise ValueError("GRPO pool schema differs from dev_items.jsonl")
    groups = {
        split: {**identities(split_clusters[split], with_items=False), "item_ids": identities(rows)["item_ids"]}
        for split, rows in (("sft", sft_views), ("grpo", grpo_items))
    }
    for split in ("dev", "eval"):
        rows = holdouts[f"{split}_items_all.jsonl"] + holdouts[f"{split}_items.jsonl"]
        group = identities(rows)
        for field in ("collections", "datasets"):
            if group[field] - set(manifest[field][split]):
                raise ValueError(f"{split} items violate the frozen manifest")
            group[field] = set(manifest[field][split])
        groups[split] = group
    for split, expected in (("sft", range(135, 140)), ("grpo", GRPO_DATASETS), ("dev", (24,)), ("eval", (59,))):
        if len(groups[split]["datasets"]) not in expected:
            raise ValueError(f"unexpected dataset count in {split}")
    grpo_cluster_count = len({cluster_id(row) for row in grpo_items})
    if (
        len(grpo_items) != len(groups["grpo"]["item_ids"])
        or len(grpo_items) != GRPO_VIEWS
        or grpo_cluster_count != sum(row["fine"] for row in split_clusters["grpo"])
        or Counter(row["condition"] for row in grpo_items) != {"clean": GRPO_VIEWS // 2, "noisy": GRPO_VIEWS // 2}
    ):
        raise ValueError("GRPO fine pool must contain unique, balanced views for every fine cluster")
    frozen_labels = {row["cl_id"] for row in frozen_views}
    sft_labels = {row["cl_id"] for row in sft_views}
    grpo_labels = {row["cl_id"] for row in grpo_items}
    lost = sorted(frozen_labels - sft_labels)
    unseen_grpo = grpo_labels - sft_labels
    return (
        sft_views,
        grpo_items,
        {
            "seed": SEED,
            "strata": strata,
            "splits": {
                split: {
                    **{k: len(v) for k, v in group.items()},
                    "collection_ids": sorted(group["collections"]),
                    "dataset_ids": sorted(group["datasets"]),
                    "views": len(group["item_ids"]),
                    "clusters_in_views": {
                        "sft": len({cluster_id(row) for row in sft_views}),
                        "grpo": grpo_cluster_count,
                    }.get(split, len(group["clusters"])),
                }
                for split, group in groups.items()
            },
            "overlap": audit_disjoint(groups),
            "grpo_holdout_marker_overlap": grpo_marker_overlap,
            "label_coverage": {
                "frozen_sft_labels": len(frozen_labels),
                "sft_labels": len(sft_labels),
                "lost_sft_label_count": len(lost),
                "lost_sft_labels": lost,
                "grpo_labels": len(grpo_labels),
                "grpo_labels_unseen_in_sft": len(unseen_grpo),
                "grpo_items_with_unseen_labels": sum(row["cl_id"] in unseen_grpo for row in grpo_items),
                "dev150_items_with_unseen_labels": sum(
                    row["cl_id"] not in sft_labels for row in holdouts["dev_items.jsonl"]
                ),
            },
        },
    )


@cache
def replay(name, arguments):
    return run_tool({"function": {"name": name, "arguments": arguments}})[2]


def search(query, **kwargs):
    return replay("search_cl", json.dumps({"query": query, **kwargs}))


def wire(result):
    return json.dumps(result)[:TOOL_RESULT_CHARS]


def returned_ids(result):
    return set(visible_candidates(result))


@cache
def direct_parents(cid):
    return TOOLS["get_cl_parents"](cid).get("parents", [])


def family_index():
    children = defaultdict(set)
    for cid, term in CL.TERMS.items():
        if CL.is_valid(cid):
            for parent in term["parents"]:
                if parent not in GENERIC and CL.is_valid(parent):
                    children[parent].add(cid)
    return children


def tissue_siblings(gold, parent, children, human_labels):
    """Use sibling labels observed in human panels from the same tissue."""
    if parent in GENERIC | UNRELATED_SIBLING_PARENTS:
        return set()
    return {cid for cid in (children[parent] & human_labels) - {gold} if not NON_MAMMALIAN.search(CL.label(cid))}


def parent_options(gold, children, human_labels):
    routes = []
    parents = sorted(
        (p for p in direct_parents(gold) if p["cl_id"] in children),
        key=lambda p: (len(children[p["cl_id"]]), p["cl_id"]),
    )
    label_tokens = set(CL.label(gold).lower().split())
    for parent in parents:
        siblings = sorted(
            tissue_siblings(gold, parent["cl_id"], children, human_labels),
            key=lambda cid: (
                -len(label_tokens & set(CL.label(cid).lower().split())),
                CL.label(cid),
                cid,
            ),
        )
        for sibling in siblings[:8]:
            query = CL.label(sibling)
            hits = search(query)
            ids = returned_ids(hits)
            if sibling not in ids or gold in ids:
                continue
            parent_result = replay("get_cl_parents", json.dumps({"cl_id": sibling}))
            if parent["cl_id"] in visible_cl_ids(wire(parent_result)):
                routes.append(
                    {
                        "query": query,
                        "parent": parent,
                        "candidate": {"cl_id": sibling, "label": query},
                        "family_size": len(siblings) + 1,
                    }
                )
            if len(routes) >= 3:
                return routes
    return routes


def miss_cluster(row):
    return row["dataset_id"], row["gold_id"], row["tissue"]


def capped_misses(misses):
    by_label = defaultdict(list)
    for row in misses:
        by_label[row["gold_id"]].append(row)
    for _, rows in sorted(by_label.items()):
        first, duplicates, seen = [], [], set()
        for row in sorted(rows, key=lambda row: hashlib.sha256(f"{SEED}:{row['item_id']}".encode()).digest()):
            key = miss_cluster(row)
            (duplicates if key in seen else first).append(row)
            seen.add(key)
        yield from (first + duplicates)[:5]


def load_real_misses(views, grpo_items):
    misses = json.loads((HARVEST / "harvest_misses.json").read_text())["misses"]
    traces = {}
    rollout_path = HARVEST / "harvest-ckpt624-sft-noisy-2000/seed0/trajectories.jsonl"
    for row in read_jsonl(rollout_path):
        iid = row["item_id"]
        if iid in traces:
            raise ValueError(f"duplicate harvest rollout {iid}")
        traces[iid] = row
    by_id = {row["item_id"]: row for row in views}
    if len(misses) != 661 or len({row["item_id"] for row in misses}) != len(misses) or len(traces) != 2000:
        raise ValueError("unexpected real-miss harvest size or duplicate IDs")
    harvested_views = []
    routes = {}
    for miss in misses:
        iid = miss["item_id"]
        item = by_id.get(iid)
        if (
            item is None
            or item["condition"] != "noisy"
            or any(item[field] != miss[field] for field in ("dataset_id", "collection_id", "tissue"))
            or (item["cl_id"], item["cl_name"]) != (miss["gold_id"], miss["gold_label"])
        ):
            raise ValueError(f"harvest item {iid} is outside its frozen noisy SFT view")
        rollout = traces[iid]
        first = rollout["trace"][0]
        args = first["args"]
        if (
            rollout["error"]
            or rollout["condition"] != "noisy"
            or rollout["gold_id"] != item["cl_id"]
            or first["tool"] != "search_cl"
            or args != {"query": miss["first_query"]}
        ):
            raise ValueError(f"harvest item {iid} has inconsistent first call")
        result = replay("search_cl", json.dumps(args))
        ids = list(visible_candidates(result))
        if first["result"] != wire(result) or ids != miss["first_result_ids"] or item["cl_id"] in ids:
            raise ValueError(f"harvest item {iid} has a mismatched or non-miss tool result")
        query = item["cl_name"]
        if item["cl_id"] not in returned_ids(search(query)):
            raise ValueError(f"harvest item {iid} cannot recover by searching its CL name")
        harvested_views.append(item)
        routes[iid] = (
            item,
            "retry",
            {
                "first_args": args,
                "first_result": first["result"],
                "hits": result,
                "first_query_kind": miss["first_query_kind"],
            },
        )
    overlap = audit_disjoint(
        {
            "harvest": identities(harvested_views),
            "grpo": identities(grpo_items),
            **{split: identities(read_jsonl(ITEMS / f"{split}_items_all.jsonl")) for split in ("dev", "eval")},
        }
    )
    selected = list(capped_misses(misses))
    return [routes[row["item_id"]] for row in selected], {
        "verified_first_results": len(misses),
        "selected_views": len(selected),
        "labels": len({row["gold_id"] for row in selected}),
        "clusters": len({miss_cluster(row) for row in selected}),
        "overlap": overlap,
    }


def cached_baselines(views, *, exclusions=None):
    """Retain valid pre-search teacher analysis and a real search returning the assigned label."""
    by_id = {item["item_id"]: item for item in views}
    accepted, removed, noise_dropped = {}, Counter(), set()
    excluded = set()

    def reject(iid, reason):
        removed[reason] += 1
        excluded.add(iid)
        if exclusions is not None:
            exclusions[iid] = reason

    for old in read_jsonl(OUTPUT / "full/trajectories.jsonl"):
        iid = old["item_id"]
        if iid not in by_id:
            continue
        item = by_id[iid]
        analysis = old["messages"][2]["content"]
        if noise_mentions(item, analysis):
            removed["stored_noise_citation"] += 1
            noise_dropped.add(iid)
            continue
        if error := analysis_error(analysis):
            removed[error] += 1
            continue
        call, result = old["messages"][2:4]
        function = call["tool_calls"][0]["function"]
        if function["name"] != "search_cl":
            raise ValueError(f"{iid}: cached Stage 1 note was not written for a first search")
        query = json.loads(function["arguments"])["query"]
        replayed = replay("search_cl", function["arguments"])
        if replayed != json.loads(result["content"]):
            raise ValueError(f"{iid}: cached Stage 1 first tool result does not replay")
        if item["cl_id"] not in returned_ids(replayed):
            reject(iid, "trajectory_query_swapped")
            continue
        accepted[iid] = {
            **old,
            "messages": [*old["messages"][:2], call, result, old["messages"][-1]],
            "stage1_note": {"source": "trajectory", "query": query},
        }
        if len(old["messages"]) > 5:
            removed["legacy_extra_turn_removed"] += 1
    recovered = 0
    with (OUTPUT / "full/teacher_cache.jsonl").open() as ledger:
        for line in ledger:
            event = json.loads(line)
            iid = event["item_id"]
            response = event.get("response")
            if (
                iid in accepted
                or iid in excluded
                or iid in noise_dropped
                or iid not in by_id
                or not response
                or response["finish_reason"] != "stop"
            ):
                continue
            try:
                draft = json.loads(response["content"] or "null")
            except json.JSONDecodeError:
                continue
            if not isinstance(draft, dict):
                continue
            item = by_id[iid]
            parsed, _ = parse_draft(draft, item["genes"])
            if not parsed:
                continue
            note, _ = parsed
            query = draft["query"]
            if noise_mentions(item, note):
                removed["recovered_draft_noise_citation"] += 1
                noise_dropped.add(iid)
                continue
            gold = item["cl_id"]
            if gold not in returned_ids(search(query)):
                reject(iid, "draft_query_swapped")
                continue
            if invalid_backticks(note, item["genes"]):
                reject(iid, "draft_invalid_backticks")
                continue
            pattern = name_pattern(query)
            if not pattern or not pattern.search(note):
                reject(iid, "draft_omits_query")
                continue
            messages = stage1_messages(item)
            execute(messages, iid, 1, "search_cl", {"query": query}, note)
            messages.append(
                {
                    "role": "assistant",
                    "thinking": "",
                    "content": json.dumps({"cell_type": CL.label(gold), "cl_id": gold}, ensure_ascii=False),
                }
            )
            accepted[iid] = {
                "item_id": iid,
                "source": "cellannotator",
                "condition": item["condition"],
                "messages": messages,
                "tools": TOOL_SPECS,
                "stage1_note": {"source": "draft", "query": query},
            }
            recovered += 1
    return accepted, dict(removed), recovered, noise_dropped


def plan(views, cached, real_retries, noise_dropped=()):
    children = family_index()
    tissue_labels = defaultdict(set)
    reserved = {}
    for item in views:
        tissue_labels[item["tissue_general"]].add(item["cl_id"])
        iid = item["item_id"]
        if item["cl_id"] not in reserved or (iid in cached and reserved[item["cl_id"]] not in cached):
            reserved[item["cl_id"]] = iid
    options = {
        (tissue, gold): parent_options(gold, children, labels)
        for tissue, labels in sorted(tissue_labels.items())
        for gold in sorted(labels)
    }
    routes = defaultdict(list)
    rng = random.Random(SEED)
    cluster_uses = Counter()
    retry_ids = {item["item_id"] for item, _, _ in real_retries}
    baseline_ids = set(reserved.values()) | set(noise_dropped)
    for item in views:
        iid, gold, condition = item["item_id"], item["cl_id"], item["condition"]
        available = options[item["tissue_general"], gold]
        if condition == "noisy" and available and iid not in retry_ids | baseline_ids:
            route = rng.choice(available)
            key = cluster_id(item)
            score = (cluster_uses[key], iid in cached, -min(route["family_size"], 12), rng.random())
            cluster_uses[key] += 1
            routes["parent", condition].append((score, (item, "parent", route)))
        if iid not in cached:
            query = CL.label(gold)
            if gold in returned_ids(search(query)):
                routes["single", condition].append(((rng.random(),), (item, "single", {"query": query})))
    planned = {key: [task for _, task in sorted(matches)] for key, matches in routes.items()}
    planned["retry", "noisy"] = real_retries
    return planned


def miss_group(kind):
    if "off gold's lineage" in kind:
        return "off_lineage"
    if "sibling of gold" in kind:
        return "sibling"
    if kind in {"exact CL name: gold's parent", "exact CL name: gold's child"}:
        return "parent_or_child"
    if kind.startswith("free text:"):
        return "free_text"
    return "other"


def dry_selection(routes, prior, by_id):
    seen = {by_id[iid]["cl_id"] for iid in prior["accepted"]}
    seen.update(by_id[row["item_id"]]["cl_id"] for row in prior["summary"]["rejections"])
    if len(seen) != 20:
        raise ValueError("dry run 5 must account for its 20 distinct labels")
    tasks, tissue_counts = [], Counter()
    for group, count in (("off_lineage", 10), ("sibling", 3), ("parent_or_child", 2), ("free_text", 1)):
        options = [task for task in routes["retry", "noisy"] if miss_group(task[2]["first_query_kind"]) == group]
        for _ in range(count):
            available = (task for task in options if task[0]["cl_id"] not in seen)
            selected = min(available, key=lambda task: tissue_counts[task[0]["tissue_general"]], default=None)
            if selected is None:
                raise ValueError(f"cannot select a new dry-run label for {group}")
            item = selected[0]
            seen.add(item["cl_id"])
            tissue_counts[item["tissue_general"]] += 1
            tasks.append(selected)
    return tasks


def calibrate(client, prior, by_id):
    cohort = [(iid, kind, row) for iid, (kind, row) in sorted(prior["accepted"].items()) if kind != "single"]
    if len(cohort) != 10:
        raise ValueError("expected all ten multi-turn dry-run 5 notes for calibration")
    records = []
    for iid, kind, row in cohort:
        item = by_id[iid]
        checks = [
            {"turn": turn, "genes": noise_mentions(item, message["content"])}
            for turn, message in enumerate(row["messages"][2:-1:2], start=1)
            if "content" in message
        ]
        records.append(
            {
                "item_id": iid,
                "kind": kind,
                "noise_rule": "reject" if any(check["genes"] for check in checks) else "pass",
                "noise_mentions": [check for check in checks if check["genes"]],
                **judge_trajectory(client, item, kind, row, calibration=True),
            }
        )
    return records


def assert_judge_keep(trajectory):
    verdict = trajectory.get("judge", {})
    if (
        verdict.get("verdict") != "keep"
        or verdict.get("failed") != []
        or not verdict.get("format_valid")
        or not verdict.get("reason")
        or verdict.get("model") != JUDGE_MODEL
        or verdict.get("prompt_sha256") != PROMPT_SHA256
    ):
        raise ValueError(f"{trajectory['item_id']}: missing independent judge keep")


def run_batch(client, tasks, workers, outcomes, *, rejections=None, regenerations=None, judgments=None):
    def record(item_id, kind, turn, attempt, reason):
        regenerations.append({"item_id": item_id, "kind": kind, "turn": turn, "attempt": attempt, "reason": reason})

    def make(client, task):
        item, kind, _ = task
        try:
            trajectory, error = make_v2_trajectory(
                client,
                task,
                record_regeneration=record if regenerations is not None else None,
            )
        except TemporaryAPIError:
            return None, "teacher_transport_failure"
        if trajectory is None or kind == "single":
            return trajectory, error
        try:
            verdict = judge_trajectory(client, item, kind, trajectory)
        except TemporaryAPIError:
            return None, "judge_transport_failure"
        if judgments is not None:
            judgment = {"item_id": item["item_id"], "kind": kind, **verdict}
            if verdict["verdict"] == "reject" and rejections is not None:
                judgment["notes"] = [
                    message["content"] for message in trajectory["messages"][2:-1:2] if "content" in message
                ]
            judgments.append(judgment)
        if verdict["verdict"] != "keep":
            return None, "judge_reject" if verdict["format_valid"] else "judge_parse_failure"
        trajectory["judge"] = verdict
        return trajectory, None

    results, stopped = generate(client, tasks, workers, make=make)
    accepted = {}
    for index, (trajectory, reason) in results.items():
        item, kind, _ = tasks[index]
        outcomes[kind, reason or "kept"] += 1
        if trajectory:
            accepted[item["item_id"]] = [kind, trajectory]
        elif rejections is not None:
            rejections.append(
                {
                    "item_id": item["item_id"],
                    "kind": kind,
                    "reason": reason,
                    "category": rejection_category(reason),
                }
            )
    if stopped:
        raise stopped
    return accepted


def complete_pool(
    client, routes, cached, accepted, workers, outcomes, *, regenerations=None, judgments=None, rejections=None
):
    chosen = dict(accepted)
    pending_retries = [task for task in routes["retry", "noisy"] if task[0]["item_id"] not in chosen]
    chosen.update(
        run_batch(
            client,
            pending_retries,
            workers,
            outcomes,
            regenerations=regenerations,
            judgments=judgments,
            rejections=rejections,
        )
    )
    retry_fallback = {item["item_id"] for item, _, _ in routes["retry", "noisy"]} - chosen.keys()

    options = iter(routes["parent", "noisy"])
    remaining = PARENT_TARGET - sum(kind == "parent" for kind, _ in chosen.values())
    while remaining > 0:
        batch = []
        for task in options:
            if task[0]["item_id"] not in chosen:
                batch.append(task)
            if len(batch) == remaining:
                break
        if not batch:
            break
        kept = run_batch(
            client, batch, workers, outcomes, regenerations=regenerations, judgments=judgments, rejections=rejections
        )
        chosen.update(kept)
        remaining -= len(kept)
        tried = sum(n for (kind, _), n in outcomes.items() if kind == "parent")
        print(f"Parent candidates tried {tried}, kept {PARENT_TARGET - remaining}", flush=True)

    missing = [
        task
        for condition in ("clean", "noisy")
        for task in routes["single", condition]
        if task[0]["item_id"] not in chosen
    ]
    chosen.update(run_batch(client, missing, workers, outcomes, regenerations=regenerations, rejections=rejections))
    for iid, row in cached.items():
        chosen.setdefault(iid, ["single", row])
    if retry_fallback - chosen.keys():
        raise ValueError(
            f"{len(retry_fallback - chosen.keys())} rejected real misses lack a validated single-search fallback"
        )
    return chosen


def freeze_parent_context(trajectory, served_call, served_result):
    messages = trajectory["messages"]
    old_call, old_result = messages[2:4]
    expected_call = {key: value for key, value in old_call.items() if key != "content"}
    expected_result = {**old_result, "content": wire(json.loads(old_result["content"]))}
    if (served_call, served_result) != (expected_call, expected_result) or set(served_call) != {"role", "tool_calls"}:
        raise ValueError(f"{trajectory['item_id']}: round-8 parent context differs from work trajectory")
    if match := PARENT_PRIOR_NOTE_REFERENCE.search(messages[4]["content"]):
        raise ValueError(f"{trajectory['item_id']}: parent Turn 2 refers to an earlier note ({match.group()})")
    return {
        **trajectory,
        "messages": [*messages[:2], served_call, served_result, *messages[4:]],
        "parent_context_only": True,
        "trained_assistant_turns": [2, 3],
        "parent_first_note": old_call["content"],
    }


def round8_parents(prior, train_path):
    if digest(train_path) != ROUND8_TRAIN_SHA256:
        raise ValueError("cleanup requires the verified round-8 training file")
    parents = {iid: row for iid, (kind, row) in prior.items() if kind == "parent"}
    hold_id = PARENT_HOLD["item_id"]
    if len(parents) != FIXED_PARENT_COUNT + 1 or hold_id not in parents:
        raise ValueError(f"round 8 has {len(parents)} parent views and must include hold {hold_id}")
    frozen, failures = {}, []
    with train_path.open() as lines:
        for line in lines:
            row = json.loads(line)
            if row["source"] != "cellannotator" or row["turn"] != "get_cl_parents":
                continue
            _, iid, _ = row["row_id"].split(":")
            if iid == hold_id:
                continue
            try:
                if iid not in parents or iid in frozen:
                    raise ValueError(f"{iid}: unexpected round-8 parent Turn-2 row")
                trajectory = parents[iid]
                assert_judge_keep(trajectory)
                frozen[iid] = ["parent", freeze_parent_context(trajectory, *row["messages"][2:4])]
            except ValueError as exc:
                failures.append(str(exc))
    if failures:
        raise ValueError(f"{len(failures)} invalid round-8 parent contexts, examples {failures[:8]}")
    if missing := (parents.keys() - {hold_id}) - frozen.keys():
        raise ValueError(f"{len(missing)} missing round-8 parent contexts, examples {sorted(missing)[:8]}")
    return frozen


def assert_stage1_query(trajectory, issued):
    provenance = trajectory.get("stage1_note")
    if not provenance or provenance.get("source") not in {"trajectory", "draft"} or provenance.get("query") != issued:
        raise ValueError(f"{trajectory['item_id']}: swapped or missing reused Stage 1 query")


def check_trajectory(item, kind, trajectory, harvested=None):
    messages = trajectory["messages"]
    if messages[:2] != stage1_messages(item) or trajectory["tools"] != TOOL_SPECS:
        raise ValueError(f"{item['item_id']}: prompt or tools differ from run_eval.py")
    if trajectory["condition"] != item["condition"] or messages[-1].get("thinking") != "":
        raise ValueError(f"{item['item_id']}: condition or final analysis has changed")
    if kind != "single" and trajectory.get("teacher_revision") != V2_TEACHER_REVISION:
        raise ValueError(f"{item['item_id']}: legacy retry or parent trajectory")
    is_retry = kind == "retry"
    parent_context = kind == "parent" and trajectory.get("parent_context_only") is True
    if is_retry:
        first_call = messages[2]
        if (
            not harvested
            or trajectory.get("real_miss_retry") is not True
            or trajectory.get("trained_assistant_turns") != [2, 3]
            or trajectory.get("first_query_kind") != harvested["first_query_kind"]
            or set(first_call) != {"role", "tool_calls"}
            or first_call["tool_calls"][0]["function"]["arguments"] != json.dumps(harvested["first_args"])
            or messages[3]["content"] != harvested["first_result"]
        ):
            raise ValueError(f"{item['item_id']}: invalid real-miss context or training targets")
    elif parent_context:
        if (
            trajectory.get("trained_assistant_turns") != [2, 3]
            or set(messages[2]) != {"role", "tool_calls"}
            or not trajectory.get("parent_first_note")
        ):
            raise ValueError(f"{item['item_id']}: invalid parent context or training targets")
        if PARENT_PRIOR_NOTE_REFERENCE.search(messages[4]["content"]):
            raise ValueError(f"{item['item_id']}: parent Turn 2 refers to earlier analysis")
    elif "trained_assistant_turns" in trajectory or "real_miss_retry" in trajectory:
        raise ValueError(f"{item['item_id']}: non-retry trajectory has real-miss metadata")
    expected_names = {
        "single": ["search_cl"],
        "retry": ["search_cl", "search_cl"],
        "parent": ["search_cl", "get_cl_parents"],
    }[kind]
    if len(messages) != 3 + 2 * len(expected_names):
        raise ValueError(f"{item['item_id']}: wrong number of turns")
    seen, results = set(), []
    for turn, (expected, assistant, tool) in enumerate(
        zip(expected_names, messages[2:-1:2], messages[3:-1:2], strict=True), start=1
    ):
        context_turn = (is_retry or parent_context) and turn == 1
        if not context_turn and (error := analysis_error(assistant["content"], seen)):
            raise ValueError(f"{item['item_id']}: {error}")
        if noise_mentions(item, assistant.get("content", "")):
            raise ValueError(f"{item['item_id']}: note cites an injected marker")
        call = assistant["tool_calls"][0]
        function = call["function"]
        if function["name"] != expected:
            raise ValueError(f"{item['item_id']}: expected {expected}")
        result = replay(expected, function["arguments"])
        served = wire(result) == tool["content"] if context_turn else result == json.loads(tool["content"])
        if not served or tool["tool_call_id"] != call["id"]:
            raise ValueError(f"{item['item_id']}: recorded tool result differs from run_eval.py")
        seen.update(visible_cl_ids(wire(result)))
        results.append(result)

    answer = json.loads(messages[-1]["content"])
    if set(answer) != {"cell_type", "cl_id"}:
        raise ValueError(f"{item['item_id']}: expected exactly two final answer keys")
    predicted = answer["cl_id"]
    gold = item["cl_id"]
    if predicted not in seen or answer["cell_type"] != CL.label(predicted):
        raise ValueError(f"{item['item_id']}: output label was absent from the visible results")
    first = json.loads(messages[2]["tool_calls"][0]["function"]["arguments"])
    route = {"query": first["query"]}
    if kind == "single" and "stage1_note" in trajectory:
        assert_stage1_query(trajectory, first["query"])
    if kind == "retry":
        second = json.loads(messages[4]["tool_calls"][0]["function"]["arguments"])
        if (
            second != {"query": item["cl_name"]}
            or first == second
            or gold in returned_ids(results[0])
            or gold not in returned_ids(results[1])
        ):
            raise ValueError(f"{item['item_id']}: invalid miss/retry sequence")
        if error := real_miss_note_error(messages[4]["content"], item["genes"], second["query"], results[0]):
            raise ValueError(f"{item['item_id']}: {error}")
    if kind == "parent":
        route["parent"] = {"label": answer["cell_type"]}
        direct_gold = {parent["cl_id"] for parent in direct_parents(gold)}
        direct_candidate = {parent["cl_id"] for parent in results[1]["parents"]}
        signal = {gene for idx, gene in enumerate(item["genes"]) if idx not in item["noise_positions"]}
        if (
            item["condition"] != "noisy"
            or predicted in GENERIC
            or predicted not in direct_gold & direct_candidate
            or results[1]["cl_id"] not in returned_ids(results[0])
            or not signal.intersection(MARKER_TAG.findall(messages[4]["content"]))
        ):
            raise ValueError(f"{item['item_id']}: invalid parent back-off")
    elif predicted != gold or predicted not in returned_ids(results[-1]):
        raise ValueError(f"{item['item_id']}: exact answer absent from the last search")
    if not is_retry and trajectory.get("teacher_revision") == V2_TEACHER_REVISION:
        first_note = trajectory["parent_first_note"] if parent_context else messages[2]["content"]
        if error := first_note_error(first_note, item, kind, route):
            raise ValueError(f"{item['item_id']}: {error}")
        if kind == "parent" and (error := note_format_error(messages[4]["content"], item["genes"], "second")):
            raise ValueError(f"{item['item_id']}: {error}")

    rows = list(assistant_rows(trajectory))
    if parent_context and [row["turn"] for row in rows] != ["get_cl_parents", "answer"]:
        raise ValueError(f"{item['item_id']}: parent targets must be Turn 2 and Turn 3")
    for row in rows:
        if row["reasoning_effort"] != "low" or json.loads(row["tools"]) != TOOL_SPECS:
            raise ValueError(f"{item['item_id']}: row evaluation parameters mismatch")
        prompt = row["messages"][:-1]
        if prompt[:2] != stage1_messages(item):
            raise ValueError(f"{item['item_id']}: row prompt mismatch")
        for call, tool, result in zip(prompt[2::2], prompt[3::2], results, strict=False):
            if "content" in call or tool["content"] != wire(result):
                raise ValueError(f"{item['item_id']}: assistant history or tool serialization mismatch")
    return rows


def verify_dry(accepted, by_id, tokenizer, harvest_by_id):
    class EvalReplay:
        def __init__(self, rows, messages):
            self.steps = iter(enumerate(messages[2::2]))
            self.rows = {len(row["messages"]) - 1: row for row in rows}
            self.messages = messages

        def post(self, request):
            turn, next_message = next(self.steps)
            prefix_length = 2 + 2 * turn
            row = self.rows.get(prefix_length)
            expected = self.messages[:2] if row is None else row["messages"][:-1]
            if (
                request["messages"] != expected
                or request["tools"] != TOOL_SPECS
                or request["reasoning_effort"] != "low"
            ):
                raise ValueError(f"turn {turn + 1}: actual run_eval.py request differs from the training prefix")
            if "tool_calls" in next_message:
                next_message = {key: value for key, value in next_message.items() if key != "content"}
            return {"choices": [{"message": next_message, "finish_reason": "stop"}]}

    verifier = HarmonyVerifier(tokenizer)
    for iid, (kind, trajectory) in accepted.items():
        if kind != "single":
            assert_judge_keep(trajectory)
        rows = check_trajectory(by_id[iid], kind, trajectory, harvest_by_id.get(iid))
        args = SimpleNamespace(
            max_turns=len(trajectory["messages"][2::2]),
            model="replay",
            seed=42,
            temperature=0,
            top_p=1,
            max_tokens=1024,
            reasoning_effort="low",
            extra_body={},
        )
        run_eval.one(EvalReplay(rows, trajectory["messages"]), args, 0, by_id[iid], {})
        for row in rows:
            verifier.inspect(row)
    return dict(Counter(kind for kind, _ in accepted.values()))


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def write_grpo(items):
    GRPO.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=GRPO.parent) as directory:
        path = Path(directory) / GRPO.name
        write_jsonl(path, items)
        loaded, _ = load_items(path, None)
        if loaded != items:
            raise ValueError("run_eval.py did not load the GRPO pool losslessly")
        path.replace(GRPO)


def usage_report(client, outcomes):
    return {
        **client.stats(),
        "outcomes": {
            kind: {reason: n for (source, reason), n in sorted(outcomes.items()) if source == kind} for kind in KINDS
        },
    }


def rejection_category(reason):
    if reason.endswith("_transport_failure"):
        return "transport_failure"
    if reason.endswith("_not_supported"):
        return "teacher_skip"
    if reason.endswith(("_parse_failure", "_token_limit", "_invalid_justification", "_note_too_long")):
        return "mechanical"
    if reason == "judge_reject":
        return "judge_reject"
    return "filter"


def dry_counts_by_kind(tasks, reused, accepted, rejections):
    tried = Counter(kind for _, kind, _ in tasks)
    tried.update(kind for kind, _ in reused.values())
    rejected = Counter(row["kind"] for row in rejections)
    if any(tried[kind] != accepted.get(kind, 0) + rejected[kind] for kind in KINDS):
        raise ValueError("dry run is missing view decisions")
    return {
        kind: {
            "tried": tried[kind],
            "accepted": accepted.get(kind, 0),
            "rejected": rejected[kind],
            "rejections_by_category": dict(Counter(row["category"] for row in rejections if row["kind"] == kind)),
        }
        for kind in KINDS
    }


def load_dry_seed():
    path = STATE / DRY_RUN_NAME
    if not path.is_file():
        raise ValueError(f"full generation requires {DRY_RUN_NAME}")
    dry = json.loads(path.read_text())
    if dry["summary"].get("teacher_revision") != V2_TEACHER_REVISION or any(
        kind != "single" and row.get("teacher_revision") != V2_TEACHER_REVISION
        for kind, row in dry["accepted"].values()
    ):
        raise ValueError(f"{DRY_RUN_NAME} contains an older teacher revision")
    return dry


def assert_parent_training_rows(rows, parents):
    first_notes = {row["parent_first_note"] for row in parents.values()}
    expected = Counter()
    for row in rows:
        if row["source"] == "cellannotator":
            _, iid, index = row["row_id"].split(":")
            if iid in parents:
                target = {"4": "get_cl_parents", "6": "answer"}.get(index)
                if target is None or row["turn"] != target or set(row["messages"][2]) != {"role", "tool_calls"}:
                    raise ValueError(f"{iid}: unexpected parent training target or first note")
                if row["messages"][2:4] != parents[iid]["messages"][2:4]:
                    raise ValueError(f"{iid}: parent context changed during assembly")
                expected[iid, index] += 1
        for message in row["messages"]:
            content = message.get("content")
            if content and any(note in content for note in first_notes):
                raise ValueError(f"{row['row_id']}: archived parent first note occurs in a training row")
    if expected != Counter({(iid, index): 1 for iid in parents for index in ("4", "6")}):
        raise ValueError("parent training rows must contain exactly one Turn 2 and Turn 3 per parent")


def assemble_v2(
    accepted,
    views,
    split_report,
    holdout_hashes,
    tokenizer,
    harvest_by_id,
    cached,
    *,
    fixed_parents=None,
    rejections=(),
):
    from datasets import load_dataset  # noqa: PLC0415

    by_id = {item["item_id"]: item for item in views}
    if fixed_parents is not None:
        actual_parents = {iid: row for iid, (kind, row) in accepted.items() if kind == "parent"}
        if (
            actual_parents != fixed_parents
            or len(actual_parents) > FIXED_PARENT_COUNT
            or PARENT_HOLD["item_id"] in actual_parents
        ):
            raise ValueError("cleanup parent set differs from the fixed round-8 set")
        if retry_ids := [iid for iid, (kind, _) in accepted.items() if kind == "retry"]:
            raise ValueError(f"cleanup has {len(retry_ids)} retry views, examples {retry_ids[:8]}")
    trajectories = [accepted[item["item_id"]][1] for item in views if item["item_id"] in accepted]
    if len(trajectories) != len(accepted):
        raise ValueError("accepted trajectory IDs must all belong to the SFT split")
    view_counts, row_counts, conditions = Counter(), Counter(), defaultdict(Counter)
    validation_failures = []
    for iid, (kind, trajectory) in accepted.items():
        try:
            if kind != "single":
                assert_judge_keep(trajectory)
            if kind == "single" and iid in cached:
                issued = json.loads(trajectory["messages"][2]["tool_calls"][0]["function"]["arguments"])["query"]
                assert_stage1_query(cached[iid], issued)
                if (
                    trajectory.get("stage1_note") != cached[iid]["stage1_note"]
                    or trajectory["messages"][2]["content"] != cached[iid]["messages"][2]["content"]
                ):
                    raise ValueError(f"{iid}: reused note provenance changed during assembly")
            checked = check_trajectory(by_id[iid], kind, trajectory, harvest_by_id.get(iid))
        except ValueError as exc:
            validation_failures.append(str(exc))
            continue
        group = kind
        if kind == "single":
            group = f"single_reused_{cached[iid]['stage1_note']['source']}" if iid in cached else "single_new"
        row_counts[group] += len(checked)
        view_counts[group] += 1
        conditions[group][by_id[iid]["condition"]] += 1
    if validation_failures:
        raise ValueError(
            f"{len(validation_failures)} trajectory validation failures, examples {validation_failures[:8]}"
        )
    retry_fraction = view_counts["retry"] / len(accepted)
    parent_fraction = view_counts["parent"] / sum(counts["noisy"] for counts in conditions.values())
    if view_counts["parent"] > PARENT_TARGET:
        raise ValueError(f"accepted {view_counts['parent']} parent trajectories, above the cap of {PARENT_TARGET}")
    exact_labels = {by_id[iid]["cl_id"] for iid, (kind, _) in accepted.items() if kind != "parent"}
    if lost := {row["cl_id"] for row in views} - exact_labels:
        reasons = defaultdict(Counter)
        for row in rejections:
            if row["kind"] == "single" and (label := by_id[row["item_id"]]["cl_id"]) in lost:
                reasons[label][row["reason"]] += 1
        examples = {label: dict(reasons[label]) for label in sorted(lost)}
        raise ValueError(f"accepted SFT trajectories lose exact supervision for {len(lost)} labels: {examples}")
    markers = audit_leakage(trajectories, views)
    rows = assemble(trajectories, anchor_sources(OUTPUT / "anchor_cache", offline=True))
    if fixed_parents is not None:
        assert_parent_training_rows(rows, fixed_parents)
    sources = Counter(row["source"] for row in rows)
    if sources[HERMES] != 478:
        raise ValueError("expected all 478 repaired cached Hermes anchors")
    row_counts["anchors"] = len(rows) - sources["cellannotator"]
    view_counts["anchors"] = len({row["row_id"].rsplit(":", 1)[0] for row in rows if row["source"] != "cellannotator"})
    anchor_views = defaultdict(set)
    for row in rows:
        if row["source"] != "cellannotator":
            anchor_views[row["source"]].add(row["row_id"].rsplit(":", 1)[0])
    verifier = HarmonyVerifier(tokenizer)
    random.Random(SEED).shuffle(rows)
    with TemporaryDirectory(dir=OUT) as directory:
        path = Path(directory) / "train_v2.jsonl"
        write_jsonl(path, rows)
        dataset = load_dataset("json", data_files=str(path), split="train", cache_dir=directory)
        for idx, (expected, row) in enumerate(zip(rows, dataset, strict=True), start=1):
            if row != expected:
                raise ValueError(f"{expected['row_id']}: JSON dataset loader changed the row schema")
            verifier.inspect(row)
            if idx % 2500 == 0:
                print(f"Verified {idx}/{len(rows)} Harmony masks", flush=True)
        if holdout_hashes != {name: digest(ITEMS / name) for name in HOLDOUT_FILES}:
            raise ValueError("a frozen held-out input changed during the run")
        train_sha256 = digest(path)
        path.replace(OUT / path.name)
    return {
        **split_report,
        "rows": len(rows),
        "views": dict(view_counts),
        "rows_by_kind": dict(row_counts),
        "views_by_condition": {kind: dict(counts) for kind, counts in conditions.items()},
        "retry_fraction": retry_fraction,
        "parent_fraction_of_noisy": parent_fraction,
        "row_sources": dict(sources),
        "anchor_fraction": row_counts["anchors"] / len(rows),
        "anchors_by_source": {
            source: {"rows": sources[source], "views": len(ids)} for source, ids in anchor_views.items()
        },
        "verified_masks": len(rows),
        "meta_leaks": 0,
        "prompt_parity": 1.0,
        "labels_kept": len(exact_labels),
        "labels_total": len({row["cl_id"] for row in views}),
        "prompt_parity_rows": sources["cellannotator"],
        "holdout_marker_audit": markers,
        "holdout_sha256": holdout_hashes,
        "train_sha256": train_sha256,
        "grpo_sha256": digest(GRPO),
    }


def production_counts(accepted, outcomes, rejections, noise_dropped):
    parent_rejected = [entry for entry in rejections if entry["kind"] == "parent"]
    parent_reasons = Counter(entry["reason"] for entry in parent_rejected)
    parent_groups = Counter(
        entry["category"] if entry["category"] in {"judge_reject", "transport_failure"} else "filter"
        for entry in parent_rejected
    )
    single_rejected = {entry["item_id"]: entry["reason"] for entry in rejections if entry["kind"] == "single"}
    completed_noise = {iid for iid in noise_dropped if iid in accepted and accepted[iid][0] == "single"}
    return {
        "parent_candidates": {
            "tried": sum(n for (kind, _), n in outcomes.items() if kind == "parent"),
            "kept": sum(kind == "parent" for kind, _ in accepted.values()),
            "not_kept": len(parent_rejected),
            "not_kept_by_reason": dict(parent_reasons),
            "not_kept_by_category": dict(parent_groups),
            "fell_back_to_single": sum(
                accepted.get(entry["item_id"], [None])[0] == "single" for entry in parent_rejected
            ),
        },
        "noise_filtered_cache": {
            "dropped": len(noise_dropped),
            "new_single_notes": len(completed_noise),
            "left_out": len(noise_dropped & single_rejected.keys()),
        },
        "new_single_search_left_out": len(single_rejected),
        "new_single_search_left_out_by_reason": dict(Counter(single_rejected.values())),
    }


def cleanup_tasks(views, cached, parents):
    tasks = []
    for item in views:
        iid = item["item_id"]
        if iid in cached or iid in parents:
            continue
        query = CL.label(item["cl_id"])
        if item["cl_id"] not in returned_ids(search(query)):
            raise ValueError(f"{iid}: single-search label query cannot return {item['cl_id']}")
        tasks.append((item, "single", {"query": query}))
    return tasks


def cleanup_paid_views(tasks, ledger):
    ready = {event["item_id"] for event in read_jsonl(ledger) if "response" in event}
    return [
        item["item_id"]
        for item, _, _ in tasks
        if f"{item['item_id']}:{V2_TEACHER_REVISION}:single:first:0" not in ready
    ]


def assert_cleanup_call_budget(paid):
    if len(paid) > CLEANUP_MAX_PAID_VIEWS:
        raise ValueError(
            f"{len(paid)} views need a new teacher call; limit {CLEANUP_MAX_PAID_VIEWS}, examples {paid[:8]}"
        )


def cleanup_reuse_report(prior, exclusions, accepted):
    report = {}
    for reason in REUSE_CLEANUP_REASONS:
        ids = {iid for iid, exclusion in exclusions.items() if exclusion == reason}
        prior_singles = {iid for iid in ids if prior.get(iid, [None])[0] == "single"}
        new_singles = sum(
            iid in accepted and accepted[iid][0] == "single" and "stage1_note" not in accepted[iid][1]
            for iid in prior_singles
        )
        report[reason] = {
            "all_sft_exclusions": len(ids),
            "round8_singles_removed": len(prior_singles),
            "round8_singles_with_new_note": new_singles,
        }
    return report


def run_cleanup(args, views, report, holdout_hashes, cached, removed, recovered, noise_dropped, exclusions):
    prior = json.loads((STATE / "accepted_full.json").read_text())
    parents = round8_parents(prior, OUT / "train_v2.jsonl")
    tasks = cleanup_tasks(views, cached, parents)
    ledger = STATE / "teacher_cache.jsonl"
    paid = cleanup_paid_views(tasks, ledger)
    reuse = cleanup_reuse_report(prior, exclusions, {})
    plan_summary = {
        "planned_views": {"parent": len(parents), "retry": 0, "single": len(views) - len(parents)},
        "single_generation_views": len(tasks),
        "views_needing_new_teacher_note": len(paid),
        "single_views_with_cached_first_reply": len(tasks) - len(paid),
        "reuse_exclusions": {reason: values["round8_singles_removed"] for reason, values in reuse.items()},
        "reused_drafts_available": sum(row["stage1_note"]["source"] == "draft" for row in cached.values()),
        "parent_hold": PARENT_HOLD,
        "grpo_sha256": digest(GRPO),
    }
    print_plan(report, plan_summary)
    assert_cleanup_call_budget(paid)
    if args.stage == "plan":
        return

    previous_teacher = json.loads((OUT / "teacher_summary.json").read_text())
    previous_assembly = json.loads((OUT / "assembly_summary.json").read_text())
    previous_rejections = [
        row for row in json.loads((STATE / "full_rejections.json").read_text()) if row["kind"] == "parent"
    ]
    hold = {**PARENT_HOLD, "kind": "parent", "category": "manual_hold"}
    old_judge = previous_teacher["judge"]
    outcomes, regenerations, rejections = Counter(), [], []
    with (STATE / "run.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        client = BasetenClient(
            ledger,
            full=True,
            cap_usd=args.cap_usd,
            env_files=(REPO / ".env",),
            request_interval=60 / 115,
        )
        if client.stats()["spent_upper_usd"] < previous_teacher["spent_upper_usd"]:
            raise ValueError("cleanup ledger does not contain the round-8 reservations")
        invocation_start = client.stats(model=MODEL)["model_calls"]
        try:
            generated = run_batch(
                client, tasks, args.workers, outcomes, rejections=rejections, regenerations=regenerations
            )
        except SpendLimit:
            print(json.dumps({"cleanup_spend_cap_usd": float(args.cap_usd), **client.stats()}), flush=True)
            raise
        judge = client.stats(model=JUDGE_MODEL)
        if judge["attempts"] != old_judge["attempts"]:
            raise ValueError(f"cleanup made {judge['attempts'] - old_judge['attempts']} judge attempts")
        accepted = {
            **{iid: ["single", row] for iid, row in cached.items() if iid not in parents},
            **parents,
            **generated,
        }
        counts = production_counts(accepted, outcomes, rejections, noise_dropped)
        parent_history = previous_assembly["parent_candidates"]
        counts["parent_candidates"] = {
            **parent_history,
            "kept": len(parents),
            "not_kept": parent_history["not_kept"] + 1,
            "not_kept_by_reason": {**parent_history["not_kept_by_reason"], "manual_hold": 1},
            "not_kept_by_category": {**parent_history["not_kept_by_category"], "manual_hold": 1},
            "fell_back_to_single": sum(
                accepted.get(row["item_id"], [None])[0] == "single" for row in [*previous_rejections, hold]
            ),
            "new_candidates_tried": 0,
        }
        counts["parent_hold"] = PARENT_HOLD
        reuse = cleanup_reuse_report(prior, exclusions, accepted)
        report["grpo_conditions"] = previous_assembly["grpo_conditions"]
        assembly = {
            **assemble_v2(
                accepted,
                views,
                report,
                holdout_hashes,
                args.tokenizer,
                {},
                cached,
                fixed_parents={iid: row for iid, (_, row) in parents.items()},
                rejections=rejections,
            ),
            **counts,
            "reuse_cleanup": reuse,
            "parent_rows_targeting_first_call": 0,
            "swapped_queries": 0,
        }
        teacher = client.stats(model=MODEL)
        usage = {
            "teacher_calls_this_invocation": teacher["local_cache_hits"] + teacher["model_calls"] - invocation_start,
            "teacher_cache_hits": teacher["local_cache_hits"],
            "new_paid_teacher_calls": teacher["model_calls"] - previous_teacher["teacher"]["model_calls"],
            "teacher_transport_retries": teacher["transport_retries"]
            - previous_teacher["teacher"]["transport_retries"],
            "judge_calls": judge["model_calls"] - old_judge["model_calls"],
            "api_usage_usd": round(teacher["api_usage_usd"] - previous_teacher["teacher"]["api_usage_usd"], 12),
            "additional_booked_usd": round(
                client.stats()["spent_upper_usd"] - previous_teacher["spent_upper_usd"], 12
            ),
        }
        teacher_summary = {
            **previous_teacher,
            **usage_report(client, outcomes),
            "accepted_views": len(accepted),
            "views": assembly["views"],
            "rows_by_kind": assembly["rows_by_kind"],
            "reused_trajectories": assembly["views"].get("single_reused_trajectory", 0),
            "reused_drafts": assembly["views"].get("single_reused_draft", 0),
            "recovered_cached_drafts": recovered,
            "cache_exclusions": removed,
            "reuse_cleanup": reuse,
            "cleanup_regenerations_by_reason": dict(Counter(row["reason"] for row in regenerations)),
            "cleanup_run_usage": usage,
            "teacher": {**previous_teacher["teacher"], **teacher},
            "judge": {**old_judge, **judge},
            "cleanup_cap_usd": float(args.cap_usd),
            "cumulative_cap_usd": 5.00,
            "parent_hold": PARENT_HOLD,
        }
        save_json(STATE / "accepted_full.json", accepted)
        save_json(STATE / "full_rejections.json", [*previous_rejections, hold, *rejections])
        save_json(OUT / "teacher_summary.json", teacher_summary)
        save_json(OUT / "assembly_summary.json", assembly)
        print(
            json.dumps(
                {
                    "rows": assembly["rows"],
                    "views": assembly["views"],
                    "rows_by_kind": assembly["rows_by_kind"],
                    "train_sha256": assembly["train_sha256"],
                    **counts,
                    "reuse_cleanup": reuse,
                    **usage,
                },
                indent=2,
            )
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "split", "dry", "full"))
    parser.add_argument("--tokenizer", default=TOKENIZER)
    parser.add_argument("--workers", type=int, default=8, choices=range(1, 9))
    parser.add_argument("--cap-usd", default="5.00", help="cumulative Baseten cap for full generation")
    parser.add_argument(
        "--no-retries", action="store_true", help="full stage with single-search and judged parents only"
    )
    args = parser.parse_args()
    if args.no_retries and args.stage not in {"full", "plan"}:
        parser.error("--no-retries applies only to plan and full generation")
    holdout_hashes = {name: digest(ITEMS / name) for name in HOLDOUT_FILES}
    views, grpo_items, report = split_data()
    coverage = report["label_coverage"]
    if coverage["lost_sft_label_count"]:
        parser.error(f"the approved split must retain every SFT label: {coverage['lost_sft_labels']}")
    if args.stage == "split":
        write_grpo(grpo_items)
        print(
            json.dumps(
                {
                    "rows": len(grpo_items),
                    "conditions": dict(Counter(row["condition"] for row in grpo_items)),
                    "clusters": len({cluster_id(row) for row in grpo_items}),
                    "labels": coverage["grpo_labels"],
                    "sha256": digest(GRPO),
                    "overlap": report["overlap"],
                    "grpo_holdout_marker_overlap": report["grpo_holdout_marker_overlap"],
                },
                indent=2,
            )
        )
        return
    grpo_hash = digest(GRPO) if GRPO.is_file() else None
    if grpo_hash != APPROVED_GRPO_SHA256 or read_jsonl(GRPO) != grpo_items:
        parser.error("the saved GRPO pool differs from the approved 700-view pool")
    by_id = {item["item_id"]: item for item in views}
    exclusions = {}
    cached, removed, recovered, noise_dropped = cached_baselines(views, exclusions=exclusions)
    if args.no_retries:
        run_cleanup(args, views, report, holdout_hashes, cached, removed, recovered, noise_dropped, exclusions)
        return
    real_retries = []
    if not args.no_retries:
        real_retries, report["real_miss_harvest"] = load_real_misses(views, grpo_items)
    harvest_by_id = {item["item_id"]: route for item, _, route in real_retries}
    routes = plan(views, cached, real_retries, noise_dropped)
    prior_path = STATE / "dry_run_5.json"
    prior = json.loads(prior_path.read_text()) if args.stage in {"plan", "dry"} and not args.no_retries else None
    tasks = dry_selection(routes, prior, by_id) if prior is not None else None
    planned = {
        "single": len(views) - (len(real_retries) + PARENT_TARGET),
        "retry": len(real_retries),
        "parent": PARENT_TARGET,
    }
    if args.stage == "plan":
        print_plan(
            report,
            {
                "cached_baselines": len(cached),
                "recovered_cached_drafts": recovered,
                "cache_exclusions": removed,
                "noise_filtered_cached_views": len(noise_dropped),
                "noise_filtered_outside_retry_selection": len(noise_dropped - harvest_by_id.keys()),
                "routes": {"/".join(k): len(v) for k, v in routes.items()},
                "dry_paid_views": len(tasks or ()),
                "planned_views": planned,
                "parent_target_is_ceiling": True,
                "dry_retry_mix": dict(
                    Counter(
                        miss_group(route["first_query_kind"]) for _, kind, route in (tasks or ()) if kind == "retry"
                    )
                ),
                "grpo_sha256": grpo_hash,
            },
        )
        return

    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / "run.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        client = BasetenClient(
            STATE / "teacher_cache.jsonl",
            full=True,
            cap_usd="0.10" if args.stage == "dry" else args.cap_usd,
            env_files=(REPO / ".env",),
            request_interval=60 / 115,
        )
        dry_path = STATE / DRY_RUN_NAME
        outcomes = Counter()
        regenerations = []
        judgments = []
        if args.stage == "dry":
            if not all((STATE / f"dry_run_{index}.json").is_file() for index in range(1, 6)):
                parser.error("preserve the first five dry runs before generating the sixth")
            if dry_path.is_file():
                parser.error("dry run 6 already exists and its calibration is frozen")
            previous_usage = prior["summary"]
            if client.stats()["spent_upper_usd"] < previous_usage["spent_upper_usd"]:
                parser.error("the shared Baseten ledger is missing earlier dry-run charges")
            calibration = calibrate(client, prior, by_id)
            rejections = []
            accepted = run_batch(
                client,
                tasks,
                args.workers,
                outcomes,
                rejections=rejections,
                regenerations=regenerations,
                judgments=judgments,
            )
            counts = verify_dry(accepted, by_id, args.tokenizer, harvest_by_id)
            if holdout_hashes != {name: digest(ITEMS / name) for name in HOLDOUT_FILES}:
                raise ValueError("a frozen held-out input changed during the dry run")
            if digest(GRPO) != grpo_hash:
                raise ValueError("the approved GRPO pool changed during the dry run")
            by_kind = dry_counts_by_kind(tasks, {}, counts, rejections)
            usage = usage_report(client, outcomes)
            models = model_attribution(client, calibration + judgments)
            sixth_teacher_calls = models["teacher"]["model_calls"] - previous_usage["model_calls"]
            sixth_teacher_spend = round(models["teacher"]["api_usage_usd"] - previous_usage["api_usage_usd"], 12)
            summary = {
                "teacher_revision": V2_TEACHER_REVISION,
                "sampled_views": len(tasks),
                "distinct_sampled_labels": len({item["cl_id"] for item, _, _ in tasks}),
                "retry_mix": dict(
                    Counter(miss_group(route["first_query_kind"]) for _, kind, route in tasks if kind == "retry")
                ),
                "accepted_views": {kind: by_kind[kind]["accepted"] for kind in KINDS},
                "by_kind": by_kind,
                "meta_leaks": 0,
                "verified_masks": sum(sum(1 for _ in assistant_rows(row)) for _, row in accepted.values()),
                "prompt_parity": 1.0,
                "rejections": rejections,
                **usage,
                "regenerations": sorted(regenerations, key=lambda row: (row["item_id"], row["turn"], row["attempt"])),
                **models,
                "sixth_run_usage": {
                    "teacher": {"model_calls": sixth_teacher_calls, "api_usage_usd": sixth_teacher_spend},
                    "judge": {
                        "model_calls": models["judge"]["model_calls"],
                        "api_usage_usd": models["judge"]["api_usage_usd"],
                    },
                },
            }
            rejected_by_id = {row["item_id"]: row for row in rejections}
            verdict_by_id = {row["item_id"]: row for row in judgments}
            decisions = []
            for item, _, route in tasks:
                iid = item["item_id"]
                decision = {
                    "item_id": iid,
                    "first_query_kind": route["first_query_kind"],
                    "label_id": item["cl_id"],
                    "outcome": "kept" if iid in accepted else rejected_by_id[iid]["category"],
                }
                if iid in rejected_by_id:
                    decision["reason"] = rejected_by_id[iid]["reason"]
                if iid in verdict_by_id:
                    decision["judge"] = verdict_by_id[iid]
                    if verdict_by_id[iid]["verdict"] == "reject":
                        decision["outcome"] = "judge_reject"
                decisions.append(decision)
            save_json(
                dry_path,
                {"summary": summary, "calibration": calibration, "decisions": decisions, "accepted": accepted},
            )
            print(json.dumps(summary, indent=2))
            return

        try:
            dry = load_dry_seed()
        except ValueError as exc:
            parser.error(str(exc))
        seed = {} if args.no_retries else dry["accepted"]
        verify_dry(seed, by_id, args.tokenizer, harvest_by_id)
        rejections = []
        accepted = complete_pool(
            client,
            routes,
            cached,
            seed,
            args.workers,
            outcomes,
            regenerations=regenerations,
            judgments=judgments,
            rejections=rejections,
        )
        save_json(STATE / "accepted_full.json", accepted)
        save_json(STATE / "full_rejections.json", rejections)
        counts = production_counts(accepted, outcomes, rejections, noise_dropped)
        print(json.dumps(counts, indent=2), flush=True)
        report["grpo_conditions"] = dict(Counter(row["condition"] for row in grpo_items))
        assembly = {
            **assemble_v2(accepted, views, report, holdout_hashes, args.tokenizer, harvest_by_id, cached),
            **counts,
        }
        models = model_attribution(client, [row["judge"] for _, row in seed.values()] + judgments)
        full_usage = {
            model: {
                key: round(models[model][key] - dry["summary"][model][key], 12)
                for key in (
                    "model_calls",
                    "transport_retries",
                    "prompt_tokens",
                    "completion_tokens",
                    "api_usage_usd",
                    "spent_upper_usd",
                )
            }
            for model in ("teacher", "judge")
        }
        teacher = {
            "requested_views": len(views),
            "accepted_views": len(accepted),
            "dry_run": dry["summary"],
            "reused_trajectories": sum(kind == "single" and iid in cached for iid, (kind, _) in accepted.items()),
            "recovered_cached_drafts": recovered,
            "cache_exclusions": removed,
            "meta_leaks": 0,
            "regenerations_by_reason": dict(Counter(row["reason"] for row in regenerations)),
            **usage_report(client, outcomes),
            **models,
            "full_run_usage": full_usage,
            "cumulative_cap_usd": 5.00,
        }
        save_json(OUT / "teacher_summary.json", teacher)
        save_json(OUT / "assembly_summary.json", assembly)
        print(json.dumps({k: assembly[k] for k in ("rows", "views", "rows_by_kind", "train_sha256")}, indent=2))
        print(json.dumps(teacher, indent=2))


def print_plan(report, details=None):
    counts = {
        split: {k: v for k, v in group.items() if not isinstance(v, list)} for split, group in report["splits"].items()
    }
    print(
        json.dumps(
            {
                "splits": counts,
                "label_coverage": report["label_coverage"],
                "overlap": report["overlap"],
                "grpo_holdout_marker_overlap": report["grpo_holdout_marker_overlap"],
                **(details or {}),
                "real_miss_harvest": report.get("real_miss_harvest"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
