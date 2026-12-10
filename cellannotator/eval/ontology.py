"""Stdlib-only Cell Ontology access for CellAnnotator: the vendored cl-basic.obo, label normalization,
the two tools the model calls (search_cl, get_cl_parents) and grading.

The tools read the ontology as released. Gold labels and predictions are compared after normalize(), on a
graph in which every normalized-away term is merged into its target (data/label_normalization.tsv).

search_cl is a hybrid in the eval loop (run_eval.run_tool with the item's genes): its lexical Cell Ontology
matches (cl-basic.obo names and EXACT synonyms) are followed by marker_candidates(), the MARKER_TOP_K labels with
the most marker overlap among the MARKER_NEAREST nearest fine-level Census reference clusters of the training
split (data/knn_reference.jsonl, top MARKER_DEPTH markers each). search_cl alone stays name lookup only.
"""
import json
import re
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
OBO = DATA / "cl-basic.obo"
NORMALIZATION_TSV = DATA / "label_normalization.tsv"
NORMALIZATION_COLUMNS = ["from_id", "from_label", "to_id", "to_label", "rule"]
REFERENCE_JSONL = DATA / "knn_reference.jsonl"
MARKER_TOP_K = 5  # marker candidates appended to a search_cl result
MARKER_DEPTH = 15  # top markers per reference cluster, and per demo query
MARKER_NEAREST = 10  # nearest reference clusters whose labels are voted on
NEAR_DUPLICATE = 0.8  # the split's near-duplicate Jaccard: a training view skips reference clusters this close

CATS = ["exact", "parent_1hop", "child_1hop", "ancestor_2plus", "descendant_2plus", "wrong_branch", "invalid_or_none"]
WEIGHT = {"exact": 1.0, "parent_1hop": 0.5}
ON_LINEAGE = {"exact", "parent_1hop", "child_1hop", "ancestor_2plus", "descendant_2plus"}


def parse_obo(path):
    """Return ({CL id: term}, header) from an OBO file; a term holds name, def, EXACT synonyms, is_a parents."""
    terms, cur, header = {}, None, {}
    in_header = True
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("["):
            in_header = False
            cur = {"parents": set(), "syn": [], "alt": []} if line == "[Term]" else None
            continue
        if in_header and ": " in line:
            k, v = line.split(": ", 1)
            header.setdefault(k, v)
            continue
        if cur is None:
            continue
        if line.startswith("id: "):
            cur["id"] = line[4:].strip()
            terms[cur["id"]] = cur
        elif line.startswith("name: "):
            cur["name"] = line[6:].strip()
        elif line.startswith("def: "):
            m = re.match(r'def: "((?:[^"\\]|\\.)*)"', line)
            cur["def"] = m.group(1).replace('\\"', '"') if m else ""
        elif line.startswith("synonym: ") and '" EXACT' in line:
            m = re.match(r'synonym: "((?:[^"\\]|\\.)*)" EXACT', line)
            if m:
                cur["syn"].append(m.group(1).replace('\\"', '"'))
        elif line.startswith("is_a: CL:"):
            cur["parents"].add(line.split()[1])
        elif line.startswith("alt_id: "):
            cur["alt"].append(line[8:].strip())
        elif line.startswith("is_obsolete: true"):
            cur["obsolete"] = True
    return {k: v for k, v in terms.items() if k.startswith("CL:")}, header


TERMS, HEADER = parse_obo(OBO)
DATA_VERSION = HEADER.get("data-version")
ALT_IDS = {a: t["id"] for t in TERMS.values() for a in t["alt"]}


def is_valid(cid):
    return cid in TERMS and not TERMS[cid].get("obsolete") and "name" in TERMS[cid]


def label(cid):
    return TERMS.get(cid, {}).get("name")


def gold_status(cid):
    """'ok', 'obsolete', 'alt_id' (merged into another term) or 'missing'."""
    if cid in TERMS:
        return "obsolete" if TERMS[cid].get("obsolete") else "ok"
    return "alt_id" if cid in ALT_IDS else "missing"


@lru_cache(maxsize=None)
def raw_ancestors(cid):
    """is_a ancestors in the ontology as released, before normalization."""
    seen, stack = set(), [cid]
    while stack:
        for p in TERMS.get(stack.pop(), {}).get("parents", ()):
            if p not in seen:
                seen.add(p)
                stack.append(p)
    return frozenset(seen)


# ------------------------------------------------------------------ label normalization
def load_normalization(path):
    """Read and check the normalization table: {from_id: to_id}. Raises ValueError on any row that is not a
    valid term merged into one of its own is_a ancestors, on a label that differs from the ontology's, and
    on a chain (a target that is itself normalized away)."""
    rows = [l.rstrip("\n").split("\t") for l in open(path, encoding="utf-8") if l.strip() and not l.startswith("#")]
    if not rows or rows[0] != NORMALIZATION_COLUMNS:
        raise ValueError(f"{path}: first row must be the header {NORMALIZATION_COLUMNS}")
    out = {}
    for r in rows[1:]:
        if len(r) != len(NORMALIZATION_COLUMNS):
            raise ValueError(f"{path}: expected {len(NORMALIZATION_COLUMNS)} tab-separated fields, got {r}")
        src, src_label, dst, dst_label, _rule = r
        if not is_valid(src) or not is_valid(dst):
            raise ValueError(f"{path}: {src} -> {dst}: both must be valid, non-obsolete CL terms")
        if label(src) != src_label or label(dst) != dst_label:
            raise ValueError(f"{path}: {src} -> {dst}: labels differ from the ontology's "
                             f"({label(src)!r}, {label(dst)!r})")
        if dst not in raw_ancestors(src):
            raise ValueError(f"{path}: {dst} is not an is_a ancestor of {src}")
        if src in out:
            raise ValueError(f"{path}: {src} listed twice")
        out[src] = dst
    chained = sorted(set(out) & set(out.values()))
    if chained:
        raise ValueError(f"{path}: targets that are themselves normalized away: {chained}")
    return out


NORMALIZATION = load_normalization(NORMALIZATION_TSV)


def normalize(cid):
    """The term a label is graded and trained as; a term outside the table is returned unchanged."""
    return NORMALIZATION.get(cid, cid)


def build_collapsed_parents():
    """{term: is_a parents} over valid terms that are not normalized away. Every parent is replaced by its
    target, and a merged term's other parents become its target's, so no is_a statement is dropped.
    Raises ValueError if the merges close a cycle."""
    out = {t: {normalize(p) for p in v["parents"] if is_valid(p)} - {t}
           for t, v in TERMS.items() if is_valid(t) and t not in NORMALIZATION}
    for src, dst in NORMALIZATION.items():
        out[dst] |= {normalize(p) for p in TERMS[src]["parents"] if is_valid(p)} - {dst}
    state = {}  # 1 = on the current path, 2 = finished

    def visit(t):
        state[t] = 1
        for p in out[t]:
            if state.get(p) == 1:
                raise ValueError(f"label normalization closes an is_a cycle through {t} and {p}")
            if p not in state:
                visit(p)
        state[t] = 2

    for t in out:
        if t not in state:
            visit(t)
    return {t: frozenset(ps) for t, ps in out.items()}


PARENTS = build_collapsed_parents()
CHILDREN = {}
for _t, _ps in PARENTS.items():
    for _p in _ps:
        CHILDREN.setdefault(_p, set()).add(_t)


def parents(cid):
    return PARENTS.get(normalize(cid), frozenset())


@lru_cache(maxsize=None)
def ancestors(cid):
    """is_a ancestors of normalize(cid) on the collapsed graph."""
    seen, stack = set(), [normalize(cid)]
    while stack:
        for p in PARENTS.get(stack.pop(), ()):
            if p not in seen:
                seen.add(p)
                stack.append(p)
    return frozenset(seen)


@lru_cache(maxsize=None)
def descendants(cid):
    """is_a descendants of normalize(cid) on the collapsed graph."""
    seen, stack = set(), [normalize(cid)]
    while stack:
        for c in CHILDREN.get(stack.pop(), ()):
            if c not in seen:
                seen.add(c)
                stack.append(c)
    return frozenset(seen)


def related(a, b):
    """True if the two labels normalize to the same term or one is an is_a ancestor of the other."""
    a, b = normalize(a), normalize(b)
    return a == b or a in ancestors(b) or b in ancestors(a)


# ------------------------------------------------------------------ tools
def _norm_text(s):
    return re.sub(r"[^a-z0-9+]+", " ", s.lower()).strip()


ENTRIES = []  # (term_id, label, normalized text, token set), one per label and EXACT synonym
for _t in TERMS.values():
    if not is_valid(_t["id"]):
        continue
    for _text in [_t["name"], *_t["syn"]]:
        _n = _norm_text(_text)
        ENTRIES.append((_t["id"], _t["name"], _n, set(_n.split())))


def search_cl(query: str, top_k: int = 5):
    """Candidate CL terms for a cell-type name or synonym: [{cl_id, label, matched, definition}]."""
    q = _norm_text(str(query))
    qt = set(q.split())
    if not qt:
        return {"error": "empty query"}

    def tok_match(a, b):  # exact, or shared prefix stem (microglia ~ microglial, cells ~ cell)
        return a == b or (min(len(a), len(b)) >= 4 and (a.startswith(b) or b.startswith(a)))

    best = {}
    for tid, lab, n, toks in ENTRIES:
        inter = sum(any(tok_match(a, b) for b in toks) for a in qt)
        if not inter and q not in n:
            continue
        s = inter / (len(qt) + len(toks) - inter) + (1.0 if n == q else 0) + (0.3 if q in n else 0)
        if s > best.get(tid, (0,))[0]:
            best[tid] = (s, lab, n)
    try:
        k = max(1, min(int(top_k), 10))
    except (TypeError, ValueError):
        k = 5
    top = sorted(best.items(), key=lambda kv: (-kv[1][0], len(kv[1][1]), kv[0]))[:k]
    out = []
    for tid, (s, lab, matched) in top:
        out.append(dict(cl_id=tid, label=lab, matched=matched if matched != _norm_text(lab) else None,
                        definition=(TERMS[tid].get("def") or "")[:160]))
    return out or {"error": f"no CL term matches {query!r}"}


def get_cl_parents(cl_id: str):
    """Label and direct is_a parents of a CL term, as released."""
    cl_id = str(cl_id).strip().replace("_", ":")
    if not is_valid(cl_id):
        return {"error": f"{cl_id!r} is not a valid CL term id"}
    return dict(cl_id=cl_id, label=label(cl_id),
                parents=[dict(cl_id=p, label=label(p)) for p in sorted(TERMS[cl_id]["parents"]) if is_valid(p)])


# ------------------------------------------------------------------ marker candidates
@lru_cache(maxsize=None)
def _fine_reference():
    """(cl_id, collection_id, top MARKER_DEPTH markers) of every fine-level reference cluster, in file order."""
    with open(REFERENCE_JSONL, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return tuple((r["cl_id"], r["collection_id"], frozenset(r["markers"][:MARKER_DEPTH])) for r in rows if r["fine"])


def _voted_marker_labels(genes, leave_out=None):
    """(label, clusters it has among the MARKER_NEAREST nearest, its best Jaccard) for every label sharing a gene:
    those among the nearest by summed Jaccard (ties by first appearance), then the rest by nearest cluster. Clusters
    are ranked by Jaccard with ``genes``, ties in reference order; with ``leave_out`` (a collection id) that
    collection's clusters and every cluster at Jaccard NEAR_DUPLICATE or more are skipped."""
    query = set(genes)
    ref = _fine_reference()
    scored = sorted(
        ((len(query & markers) / len(query | markers), -i) for i, (_, _, markers) in enumerate(ref)), reverse=True
    )
    neighbours = [
        (sim, -negi)
        for sim, negi in scored
        if sim > 0 and (leave_out is None or (ref[-negi][1] != leave_out and sim < NEAR_DUPLICATE))
    ]
    summed, count, best = {}, {}, {}
    for sim, i in neighbours[:MARKER_NEAREST]:
        lab = ref[i][0]
        summed[lab] = summed.get(lab, 0.0) + sim
        count[lab] = count.get(lab, 0) + 1
        best.setdefault(lab, sim)
    voted = sorted(summed, key=lambda lab: -summed[lab])
    for sim, i in neighbours[MARKER_NEAREST:]:
        best.setdefault(ref[i][0], sim)
    rest = [lab for lab in dict.fromkeys(ref[i][0] for _, i in neighbours) if lab not in summed]
    return [(lab, count.get(lab, 0), best[lab]) for lab in voted + rest]


def marker_candidates(genes, *, leave_out=None):
    """Top MARKER_TOP_K fine-reference CL candidates ranked by marker Jaccard vote over the MARKER_NEAREST nearest
    training clusters (excluding ``leave_out`` collection and Jaccard >= NEAR_DUPLICATE when set)."""
    return [
        dict(
            cl_id=lab,
            label=label(lab),
            matched=f"markers: {clusters} of the {MARKER_NEAREST} nearest reference clusters, best overlap {best:.2f}",
            definition=(TERMS[lab].get("def") or "")[:160],
        )
        for lab, clusters, best in _voted_marker_labels(genes, leave_out)[:MARKER_TOP_K]
    ]


def append_marker_candidates(named, genes, *, leave_out=None):
    """Hybrid search_cl result: lexical CL matches (or search_cl's error when there are none) followed by
    fine-reference marker candidates."""
    names = named if isinstance(named, list) else []
    extra = marker_candidates(genes, leave_out=leave_out)
    return names + extra if names or extra else named


# ------------------------------------------------------------------ grading
def grade(gold, pred):
    """One of CATS for a predicted CL id against a gold CL id, both normalized first. Raises ValueError
    when the gold label is not a valid term: a bad gold label is a data error, never a model error."""
    if not is_valid(gold):
        raise ValueError(f"gold label {gold!r} is not a valid CL term")
    pred = (pred or "").strip()
    if not pred.startswith("CL:") or not is_valid(pred):
        return "invalid_or_none"
    gold, pred = normalize(gold), normalize(pred)
    if pred == gold:
        return "exact"
    if pred in PARENTS[gold]:
        return "parent_1hop"
    if gold in PARENTS[pred]:
        return "child_1hop"
    if pred in ancestors(gold):
        return "ancestor_2plus"
    if pred in descendants(gold):
        return "descendant_2plus"
    return "wrong_branch"
