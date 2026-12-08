"""Generate grounded Stage 1 trajectories using the vendored Cell Ontology tools."""

import argparse
import fcntl
import gzip
import hashlib
import json
import re
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from functools import lru_cache

from ..eval.run_eval import CL, SYSTEM, TOOL_RESULT_CHARS, TOOL_SPECS, TOOLS, USER
from .llm_client import APIError, BasetenClient, SpendLimit, TemporaryAPIError
from .sft_views import DATA, OUTPUT, REPO, cluster_id, load_views, write_jsonl

CATALOG = DATA / "ncbi/Homo_sapiens.gene_info.gz"
MARKER_TAG = re.compile(r"`([A-Za-z0-9][A-Za-z0-9.\-]*)`")
WORD = re.compile(r"[A-Za-z0-9]+(?:[.\-][A-Za-z0-9]+)*")
CL_ID = re.compile(r"CL[:_]\d+", re.I)
CL_CURIE = re.compile(r"CL[:_]\d{7}(?!\d)", re.I)
META_LEAK = re.compile(
    r"\bgold\b|target\s+cell\s+type|ground\s+truth|\bsupplied\b|\brefined\s+options?\b"
    r"|\bthe\s+target\b|\bprovided\s+parent\b",
    re.I,
)
V2_TEACHER_REVISION = "v2r6"
NOTE_LIMIT = 550
INTERNAL_FIELD = re.compile(
    r"\b(?:marker_genes|eligible_marker_citations|first_query|first_results|next_search|displayed_genes|"
    r"final_answer|noise_positions|tool_calls|cell_type|cl_id|hits_claim_true|no_double_use|prefers_next|"
    r"marker_claims_sound|self_consistent|first_note_lineage_only|ambiguity_matches_answer)\b|"
    r"[`\"](?:note|query|candidate|candidates|skip|kind|tissue|calls|arguments|result|verdict|failed|reason)[`\"]"
    r"\s*:",
    re.I,
)
RETRY_HINDSIGHT = re.compile(
    r"\b(?:correct\s+(?:label|answer|type)|true\s+(?:label|type|identity)|actual\s+(?:label|type)|"
    r"should\s+have\s+searched|annotated\s+as|annotations?|(?:earlier|previous|prior)\s+(?:note|reasoning|analysis))\b",
    re.I,
)
GENE_QUALIFIER = re.compile(
    r"\b([A-Za-z][A-Za-z0-9.\-]*?)[- ]"
    r"(?:positive|negative|expressing|dependent|independent|enriched|associated|high|low|driven)\b",
    re.I,
)
DRAFT = (
    "You are a single-cell annotation teacher. Write a cautious biological justification for the supplied "
    "target using the tissue and listed marker genes. Return one JSON object with 'sentences' (an array of "
    "exactly two short sentences) and 'query' (a Cell Ontology cell-type name or synonym to search). "
    "In the sentences, wrap every gene symbol in backticks and cite at least one listed gene. "
    "Copy symbols exactly. Do not mention any other genes, including unlisted subtype markers. "
    "Acknowledge weak evidence where appropriate. Keep the query short and omit ontology IDs. "
    "Discuss only the biological evidence, without referring to any supplied answer or annotation."
)
RECOVERY = (
    "Explain why the next Cell Ontology call follows from the first search and shown markers. "
    "Return a JSON object with only 'note', one brief complete sentence ending in a period. "
    "Describe the reason for the supplied next action, without predicting its results. "
    "Use only the tissue, displayed markers, first query and actual first-search candidates as evidence. "
    "If you name a gene, copy a displayed symbol exactly and put it in backticks. "
    "Do not put other words in backticks. Cite only CL IDs from the displayed candidates. "
    "Discuss only the biological evidence and tool results, without referring to any supplied answer or annotation."
)
FIRST_NOTE = (
    "Write one short 'note' for a human single-cell annotation. Name the exact query as the cell type "
    "you would test, and cite two to four displayed markers that make it a plausible hypothesis. Use "
    "natural wording suited to this panel instead of a fixed template. Do not discuss "
    "search results, propose a different cell type, or argue against the query. If it is biologically "
    'implausible, return only {"skip": true}. '
)
LINEAGE_NOTE = (
    "Connect the markers to the broad lineage or tissue compartment, then name the query as a tentative "
    "hypothesis. Never claim that a marker is specific to the queried subtype. "
)
RETRY_NOTE = (
    "Write a 'note' in the voice of the annotator immediately after seeing the initial search results. "
    "Explain why the returned types do not fit the displayed markers, then name next_search as a hypothesis "
    "to test and cite the marker evidence that favors it. Use two to four distinct displayed markers, at "
    "most two sentences, and at most 550 characters. Do not infer absence from this panel or discuss "
    "how the first query was chosen. If the evidence is only generic lineage, if no marker separates the "
    'next hypothesis from the hits, or if the hits fit equally well, return only {"skip": true}. '
)
PARENT_NOTE = (
    "Write a short 'note' explaining which displayed markers support a shared lineage, why the panel is "
    "ambiguous or noisy at subtype resolution, and why looking up the returned candidate's parent is "
    "appropriate. Do not name or predict the parent. If the markers strongly resolve a subtype or the "
    'candidate lineage is implausible, return only {"skip": true}. '
)
NOTE_RULES = (
    "Backtick only individual gene symbols present in the marker panel. Write cell-type names in plain text. "
    "Cite at most four markers in the note. "
    "For cell-type phrasing you may use symbols from the query being issued or earlier returned labels. "
    "Omit ontology IDs and references to instructions, candidate options, a benchmark, or an answer key. "
    "Return one JSON object with the requested keys."
)
SUBTYPE_MARKER_CLAIM = re.compile(
    r"\bsubtype[- ]specific\b|\b(?:diagnostic|defining|recognized|specific|hallmark)\s+markers?\s+(?:of|for)\b",
    re.I,
)
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
EVIDENCE_REFERENCE = re.compile(
    r"\b(?:therefore|thus|(?:these|those|the same|this|that) (?:markers?|genes?|evidence|signal|pattern))\b",
    re.I,
)


def visible_cl_ids(text):
    return {term.upper().replace("_", ":") for term in CL_CURIE.findall(text)}


def analysis_error(text, seen=()):
    if META_LEAK.search(text):
        return "meta_leak"
    if visible_cl_ids(text).difference(seen):
        return "unshown_recovery_term"
    return None


@lru_cache(maxsize=1)
def gene_symbols():
    with gzip.open(CATALOG, "rt", encoding="utf-8") as handle:
        next(handle)
        return frozenset(line.split("\t", 3)[2] for line in handle)


@lru_cache(maxsize=4096)
def name_pattern(name, *, plurals=True):
    # Match an entire cell-type name with flexible punctuation.
    words = re.findall(r"[A-Za-z0-9+]+", name)
    if not words:
        return None
    tokens = []
    for idx, word in enumerate(words):
        token = re.escape(word)
        if plurals and (
            word.lower() in {"cell", "neuron", "progenitor"} or (idx == len(words) - 1 and word.isalpha())
        ):
            if word.lower().endswith(("ch", "sh", "x", "z", "ss")):
                token += "(?:es)?"
            elif len(word) > 1 and word.lower().endswith("y") and word[-2].lower() not in "aeiou":
                token = re.escape(word[:-1]) + "(?:y|ies)"
            elif not word.lower().endswith("s"):
                token += "s?"
        tokens.append(r"`?" + token + r"`?")
    tokens = r"[\s,\-/()]+".join(tokens)
    return re.compile(r"(?<![\w+])" + tokens + r"(?![\w+])", re.I)


def invalid_backticks(text, genes):
    tagged = MARKER_TAG.findall(text)
    return text.count("`") != 2 * len(tagged) or not set(tagged).issubset(genes)


def has_unshown_genes(text, genes, *, require_citation=False, symbols=None, ontology_names=()):
    """Allow unquoted ontology words while requiring every citation to be a displayed marker."""
    shown = set(genes)
    if invalid_backticks(text, shown) or (require_citation and not MARKER_TAG.search(text)):
        return True
    if symbols is None:
        symbols = gene_symbols()
    allowed = {
        word.upper() for name in ontology_names for word in WORD.findall(name) + re.findall(r"[A-Za-z0-9]+", name)
    }
    mentions = set(WORD.findall(text))
    for gene in GENE_QUALIFIER.findall(text):
        mentions.add(gene.upper())
    return any(word in symbols and word not in shown and word.upper() not in allowed for word in mentions)


def safe_text(text, limit):
    return isinstance(text, str) and 0 < len(text.strip()) <= limit and "\n" not in text and "<|" not in text


def parse_draft(data, genes):
    sentences, query = data.get("sentences"), data.get("query")
    if not isinstance(sentences, list) or len(sentences) != 2:
        return None, "invalid_justification"
    for sentence in sentences:
        if not safe_text(sentence, 260) or not sentence.strip().endswith("."):
            return None, "invalid_justification"
        if re.search(r"[.!?]\s+[A-Z]", sentence):
            return None, "invalid_justification"
    justification = " ".join(sentence.strip() for sentence in sentences)
    if error := analysis_error(justification):
        return None, error
    if not safe_text(query, 120) or CL_ID.search(query):
        return None, "invalid_query"
    # Keep the historical Stage 1 draft validator for cached single searches.
    query_pattern = name_pattern(query, plurals=False)
    evidence = query_pattern.sub(" ", justification) if query_pattern else justification
    if has_unshown_genes(evidence, genes, require_citation=True):
        return None, "gene_filter"
    if has_unshown_genes(query, genes):
        return None, "gene_filter"
    return (justification, query.strip()), None


def request_json(client, item_id, system, prompt, *, max_tokens):
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
    ]
    response = client.complete(item_id, messages, max_tokens=max_tokens)
    if response["finish_reason"] == "length":
        return None, "token_limit"
    if response["finish_reason"] != "stop" or not response["content"]:
        return None, "parse_failure"
    try:
        data = json.loads(response["content"])
    except json.JSONDecodeError:
        return None, "parse_failure"
    if not isinstance(data, dict):
        return None, "parse_failure"
    return data, None


def ask(client, item_id, system, prompt, *, max_tokens):
    result, _ = request_json(client, item_id, system, prompt, max_tokens=max_tokens)
    return result or {}


def execute(messages, item_id, turn, name, args, note):
    call_id = f"call_{item_id}_{turn}"
    result = TOOLS[name](**args)
    messages.extend(
        [
            {
                "role": "assistant",
                "content": note,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps(result, ensure_ascii=False)},
        ]
    )
    return result


def candidates(result):
    return {row["cl_id"]: row["label"] for row in result} if isinstance(result, list) else {}


def visible_candidates(result):
    wire = json.dumps(result)[:TOOL_RESULT_CHARS]
    return {
        cid: label
        for cid, label in candidates(result).items()
        if json.dumps(cid) in wire and json.dumps(label) in wire
    }


def recovery_call(query, found, gold, gold_name, genes):
    if gold in found:
        return "get_cl_parents", {"cl_id": gold}
    if gold_name.casefold() != query.casefold() and not has_unshown_genes(gold_name, genes):
        return "search_cl", {"query": gold_name}
    return "search_cl", {"query": query, "top_k": 10}


def parse_recovery(data, genes, found):
    note = data.get("note")
    if not safe_text(note, 240):
        return None, "invalid_recovery"
    note = note.strip()
    if not note.endswith(".") or re.search(r"[.!?]\s+\S", note):
        return None, "invalid_recovery"
    if has_unshown_genes(note, genes, ontology_names=found.values()):
        return None, "gene_filter"
    if error := analysis_error(note, found):
        return None, error
    return note, None


def make_trajectory(client, item, *, extra_recovery=None):
    item_id, gold, genes = item["item_id"], item["cl_id"], item["genes"]
    context = {"tissue": item["tissue"], "marker_genes": genes, "gold_cl_id": gold, "gold_cl_name": item["cl_name"]}
    draft, error = parse_draft(ask(client, item_id, DRAFT, context, max_tokens=320), genes)
    if error:
        return None, error

    note, query = draft
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER.format(tissue=item["tissue"], genes=", ".join(genes))},
    ]
    result = execute(messages, item_id, 1, "search_cl", {"query": query}, note)
    found = visible_candidates(result)
    if extra_recovery is None:
        extra_recovery = int(hashlib.sha256(item_id.encode()).hexdigest()[:8], 16) % 10 == 0
    if gold not in found or extra_recovery:
        name, args = recovery_call(query, found, gold, item["cl_name"], genes)
        followup = ask(
            client,
            item_id + ":recovery_note",
            RECOVERY,
            {
                "tissue": item["tissue"],
                "marker_genes": genes,
                "initial_query": query,
                "candidates": found,
                "next_call": {"name": name, "arguments": args},
            },
            max_tokens=192,
        )
        rationale, error = parse_recovery(followup, genes, found)
        if error:
            return None, error
        result = execute(messages, item_id, 2, name, args, rationale)
        if name == "search_cl":
            found.update(candidates(result))
        elif "error" in result:
            return None, "invalid_recovery"
    if gold not in found:
        return None, "gold_missing"

    answer = json.dumps({"cell_type": item["cl_name"], "cl_id": gold}, ensure_ascii=False)
    messages.append({"role": "assistant", "content": answer, "thinking": ""})
    return {
        "item_id": item_id,
        "source": "cellannotator",
        "condition": item["condition"],
        "messages": messages,
        "tools": TOOL_SPECS,
    }, None


def stage1_messages(item):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER.format(tissue=item["tissue"], genes=", ".join(item["genes"]))},
    ]


def first_note_error(note, item, kind, route):
    if error := note_format_error(note, item["genes"], "first"):
        return error
    if error := analysis_error(note):
        return f"first_{error}"
    query = name_pattern(route["query"])
    if not query or not query.search(note):
        return "first_omits_query"
    if kind != "single":
        names = {item["cl_name"], *CL.TERMS.get(item["cl_id"], {}).get("syn", ())}
        if kind == "parent":
            names.add(route["parent"]["label"])
        outside_query = query.sub(" ", note)
        if any((pattern := name_pattern(name)) and pattern.search(outside_query) for name in names):
            return "first_names_hidden_label"
        if SUBTYPE_MARKER_CLAIM.search(note):
            return "first_requires_lineage_evidence"
    markers = MARKER_TAG.findall(note)
    if len(set(markers)) < 2:
        return "first_marker_count"
    if has_unshown_genes(note, item["genes"], require_citation=True, ontology_names=(route["query"],)):
        return "first_gene_filter"
    return None


def retry_note_error(note, genes, query):
    pattern = name_pattern(query)
    sentences = SENTENCE_BOUNDARY.split(note)
    mentions = [idx for idx, sentence in enumerate(sentences) if pattern.search(sentence)]
    if not mentions:
        return "second_omits_next_query"
    for idx in mentions:
        evidence = sentences[idx]
        if idx and EVIDENCE_REFERENCE.search(evidence):
            evidence = sentences[idx - 1] + " " + evidence
        if set(MARKER_TAG.findall(evidence)).intersection(genes):
            return None
    return "second_missing_refinement_marker"


def note_format_error(note, genes, turn):
    if isinstance(note, str) and len(note.strip()) > NOTE_LIMIT:
        return f"{turn}_note_too_long"
    if not safe_text(note, NOTE_LIMIT):
        return f"{turn}_invalid_justification"
    if INTERNAL_FIELD.search(note):
        return f"{turn}_internal_field"
    if invalid_backticks(note, genes):
        return f"{turn}_invalid_backticks"
    if len(MARKER_TAG.findall(note)) > 4:
        return f"{turn}_too_many_markers"
    return None


def injected_genes(item):
    return tuple(item["genes"][position] for position in item.get("noise_positions", ()))


def noise_mentions(item, note):
    return [gene for gene in injected_genes(item) if re.search(r"(?<!\w)" + re.escape(gene) + r"(?!\w)", note, re.I)]


NOISE_COMMENT = re.compile(
    r"\b(?:injected|noise\s+genes?|(?:genes?|markers?)\s+(?:are\s+)?(?:unrelated|to\s+be\s+ignored)|"
    r"(?:ignore|disregard)\s+(?:the\s+)?(?:genes?|markers?))\b",
    re.I,
)


def draft_v2_note(client, item, kind, turn, instruction, context, validate, skip_reason, record_regeneration):
    error = None
    extra_attempt = False
    excluded = set(injected_genes(item))
    if excluded:
        context = {**context, "eligible_marker_citations": [gene for gene in item["genes"] if gene not in excluded]}
        instruction += (
            "Use only eligible_marker_citations in marker claims and do not name genes outside that list, "
            "even in plain text. Do not mention this restriction or comment on excluded genes. "
        )
    for attempt in range(3):
        feedback = ""
        if error:
            if record_regeneration is not None:
                record_regeneration(item["item_id"], kind, turn, attempt, error)
            if error.endswith("_too_many_markers"):
                feedback = "The previous draft cited more than four markers. Cite at most four. "
            elif error.endswith("_note_too_long"):
                feedback = "The previous draft exceeded 550 characters. Shorten it to at most 550 characters. "
            elif error.endswith(("_noise_gene", "_noise_comment")):
                feedback = "The previous draft named an ineligible gene or discussed excluding genes. Omit both. "
            else:
                feedback = "Use a brief note with valid JSON and follow the evidence and naming rules. "
        key = f"{item['item_id']}:{V2_TEACHER_REVISION}:{kind}:{turn}:{attempt}"
        draft, failure = request_json(client, key, instruction + NOTE_RULES + feedback, context, max_tokens=320)
        if failure:
            error = f"{turn}_{failure}"
        elif draft.get("skip") is True:
            return None, skip_reason
        else:
            note = draft.get("note")
            if isinstance(note, str) and noise_mentions(item, note):
                error = f"{turn}_noise_gene"
            elif isinstance(note, str) and NOISE_COMMENT.search(note):
                error = f"{turn}_noise_comment"
            elif not (error := validate(note)):
                return note.strip(), None
        # Give length and marker-count failures two opportunities to regenerate.
        extra_attempt |= error.endswith(("_note_too_long", "_too_many_markers", "_noise_gene", "_noise_comment"))
        if attempt == 1 and not extra_attempt:
            break
    return None, error


def real_miss_note_error(note, genes, query, hits):
    if error := note_format_error(note, genes, "second"):
        return error
    if RETRY_HINDSIGHT.search(note):
        return "second_meta_leak"
    found = visible_candidates(hits)
    if error := analysis_error(note, visible_cl_ids(json.dumps(hits)[:TOOL_RESULT_CHARS])):
        return f"second_{error}"
    if len(SENTENCE_BOUNDARY.split(note.strip())) > 2:
        return "second_sentence_limit"
    if len(set(MARKER_TAG.findall(note))) < 2:
        return "second_marker_count"
    if has_unshown_genes(note, genes, ontology_names=(*found.values(), query)):
        return "second_gene_filter"
    return retry_note_error(note, genes, query)


def make_real_miss_retry(client, item, route, record_regeneration):
    item_id, genes = item["item_id"], item["genes"]
    next_query = item["cl_name"]
    hits = route["hits"]
    context = {
        "tissue": item["tissue"],
        "marker_genes": genes,
        "first_query": route["first_args"]["query"],
        "first_results": route["first_result"],
        "next_search": next_query,
    }
    note, error = draft_v2_note(
        client,
        item,
        "retry",
        "second",
        RETRY_NOTE,
        context,
        lambda note: real_miss_note_error(note, genes, next_query, hits),
        "retry_not_supported",
        record_regeneration,
    )
    if error:
        return None, error
    messages = stage1_messages(item)
    call_id = f"call_{item_id}_1"
    messages.extend(
        [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": "search_cl", "arguments": json.dumps(route["first_args"])},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": call_id, "content": route["first_result"]},
        ]
    )
    execute(messages, item_id, 2, "search_cl", {"query": next_query}, note)
    trajectory = finish_v2(item, messages, item["cl_id"], next_query)
    trajectory.update(real_miss_retry=True, trained_assistant_turns=[2, 3], first_query_kind=route["first_query_kind"])
    return trajectory, None


def finish_v2(item, messages, target, name):
    answer = {"cell_type": name, "cl_id": target}
    messages.append({"role": "assistant", "content": json.dumps(answer, ensure_ascii=False), "thinking": ""})
    return {
        "item_id": item["item_id"],
        "source": "cellannotator",
        "condition": item["condition"],
        "teacher_revision": V2_TEACHER_REVISION,
        "messages": messages,
        "tools": TOOL_SPECS,
    }


def make_v2_trajectory(client, task, *, record_regeneration=None):
    item, kind, route = task
    if kind == "retry":
        return make_real_miss_retry(client, item, route, record_regeneration)
    if kind not in {"single", "parent"}:
        raise ValueError(f"unknown trajectory kind {kind}")
    item_id, genes = item["item_id"], item["genes"]
    name, target = item["cl_name"], item["cl_id"]
    context = {"tissue": item["tissue"], "marker_genes": genes, "query": route["query"]}
    instruction = FIRST_NOTE if kind == "single" else FIRST_NOTE + LINEAGE_NOTE
    first, error = draft_v2_note(
        client,
        item,
        kind,
        "first",
        instruction,
        context,
        lambda note: first_note_error(note, item, kind, route),
        "first_query_not_supported",
        record_regeneration,
    )
    if error:
        return None, error

    messages = stage1_messages(item)
    result = execute(messages, item_id, 1, "search_cl", {"query": route["query"]}, first)
    if kind == "parent":
        found = visible_candidates(result)
        followup = {**context, "candidates": found, "candidate": route["candidate"]}
        target, name = route["parent"]["cl_id"], route["parent"]["label"]
        signal = {gene for index, gene in enumerate(genes) if index not in item["noise_positions"]}

        def validate_parent(note):
            if error := note_format_error(note, genes, "second"):
                return error
            if leak := analysis_error(note, found):
                return f"second_{leak}"
            if name_pattern(name).search(note) and target not in found:
                return "second_names_unseen_parent"
            if has_unshown_genes(note, genes, require_citation=True, ontology_names=found.values()):
                return "second_gene_filter"
            if not signal.intersection(MARKER_TAG.findall(note)):
                return "rationale_cites_only_noise"
            return None

        note, error = draft_v2_note(
            client,
            item,
            kind,
            "second",
            PARENT_NOTE,
            followup,
            validate_parent,
            "parent_not_supported",
            record_regeneration,
        )
        if error:
            return None, error
        execute(messages, item_id, 2, "get_cl_parents", {"cl_id": route["candidate"]["cl_id"]}, note)
    return finish_v2(item, messages, target, name), None


def dry_sample(views, count):
    """Balanced dry sample with one item per cluster across the two conditions."""
    grouped = {"clean": [], "noisy": []}
    seen = set()
    limits = {"clean": (count + 1) // 2, "noisy": count // 2}
    for condition in ("noisy", "clean"):
        for view in views:
            if len(grouped[condition]) == limits[condition]:
                break
            key = cluster_id(view)
            if view["condition"] == condition and key not in seen:
                grouped[condition].append(view)
                seen.add(key)
        if len(grouped[condition]) != limits[condition]:
            raise ValueError("not enough distinct clusters for the dry sample")
    return [grouped[("clean", "noisy")[i % 2]][i // 2] for i in range(count)]


def generate(client, items, workers, *, make=make_trajectory):
    """Bound queued work and drain active requests before reporting a stopped run."""
    results = {}
    stopped = None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        remaining = iter(enumerate(items))
        pending = {}
        for _, (index, item) in zip(range(workers), remaining, strict=False):
            pending[pool.submit(make, client, item)] = index
        while pending:
            ready, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in ready:
                index = pending.pop(future)
                try:
                    results[index] = future.result()
                except (APIError, SpendLimit) as exc:
                    if stopped is None or not isinstance(exc, TemporaryAPIError):
                        stopped = exc
            if stopped is None:
                for _, (index, item) in zip(ready, remaining, strict=False):
                    pending[pool.submit(make, client, item)] = index
            if len(results) and len(results) % (250 if len(items) > 50 else 10) < len(ready):
                stats = client.stats()
                print(
                    f"{len(results)}/{len(items)} items processed, ${stats['spent_upper_usd']:.4f} booked", flush=True
                )
    return results, stopped


def summarize(client, items, results, stopped):
    decisions, kept = [], []
    for index, (row, reason) in sorted(results.items()):
        item = items[index]
        decisions.append({"item_id": item["item_id"], "condition": item["condition"], "status": reason or "kept"})
        if row is not None:
            kept.append(row)
    counts = Counter(row["condition"] for row in decisions)
    accepted = Counter(row["condition"] for row in kept)
    stats = client.stats({row["item_id"] for row in decisions})
    summary = {
        **stats,
        "processed": len(decisions),
        "requested": len(items),
        "kept": len(kept),
        "pass_rate": len(kept) / len(decisions) if decisions else None,
        "by_condition": {
            condition: {"processed": total, "kept": accepted[condition], "pass_rate": accepted[condition] / total}
            for condition, total in sorted(counts.items())
        },
        "outcomes": dict(Counter(row["status"] for row in decisions)),
        "accepted_with_recovery": sum(len(row["messages"]) == 7 for row in kept),
        "stopped": str(stopped) if stopped else None,
    }
    return kept, decisions, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", type=int, default=50, metavar="ITEMS")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--cap-usd")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--requests-per-minute", type=int, default=115)
    args = parser.parse_args()
    if args.dry_run < 1 or (args.full and args.cap_usd is None):
        parser.error("use a positive dry run size or --full with an explicit cap")
    if not 1 <= args.workers <= 8:
        parser.error("--workers must be between 1 and 8")
    if args.requests_per_minute < 1:
        parser.error("--requests-per-minute must be positive")
    views = load_views()
    items = views if args.full else dry_sample(views, args.dry_run)
    out = OUTPUT / ("full" if args.full else "dry_run")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("ab") as run_lock:
        try:
            fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"generation already running in {out}")
        client = BasetenClient(
            out / "teacher_cache.jsonl",
            full=args.full,
            cap_usd=args.cap_usd or "1.00",
            env_files=(REPO / ".env",),
            request_interval=60 / args.requests_per_minute,
            reuse=OUTPUT / "dry_run/teacher_cache.jsonl" if args.full else None,
        )
        print(f"{len(items)} views, {args.workers} workers, {args.requests_per_minute} requests/minute", flush=True)
        results, stopped = generate(client, items, args.workers)
        kept, decisions, summary = summarize(client, items, results, stopped)
        for filename, rows in (("trajectories.jsonl", kept), ("teacher_decisions.jsonl", decisions)):
            target = out / filename
            temporary = target.with_suffix(".tmp")
            write_jsonl(temporary, rows)
            temporary.replace(target)
        target = out / "teacher_summary.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(summary, indent=2) + "\n")
        temporary.replace(target)
        print(json.dumps(summary, indent=2))
    if stopped:
        raise SystemExit(75 if isinstance(stopped, TemporaryAPIError) else 2)


if __name__ == "__main__":
    main()
