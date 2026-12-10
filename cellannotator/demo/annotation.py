"""Annotates one cluster with the served CellAnnotator model through run_eval.py's prompt, tools, vendored ontology
and request settings. search_cl is run_eval.py's hybrid: lexical Cell Ontology matches, then the top-5 candidates by
marker overlap of the first 15 given markers with the frozen training-split reference (ontology.marker_candidates).
Mode fast is one greedy pass. Mode triage samples five passes at temperature 0.7 and reports their plurality answer
with a confidence tier calibrated on dev-150. Standard library only.
"""

import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from ..eval.run_eval import (
    CL,
    SYSTEM,
    TOOL_RESULT_CHARS,
    TOOL_SPECS,
    USER,
    Client,
    TransportError,
    parse_final,
    request_seed,
    run_tool,
    strip_none,
)

MAX_MARKERS = 30
MAX_TISSUE_CHARS = 80
MAX_GENE_CHARS = 30
TISSUE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ,()'/-]*")
GENE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# A gene the reasoning cites: a backticked symbol, the form the SFT teacher notes were written in.
CITED_GENE = re.compile(r"`([A-Za-z0-9][A-Za-z0-9.\-]*)`")
# The channel names the image's text reasoning parser leaves around the reasoning of a turn.
CHANNEL_NAMES = re.compile(r"^\s*analysis|assistant\s*$")
# run_eval.py's request settings for every reported number, and the k=5 vote runs' sampling for triage.
REQUEST = {"top_p": 1.0, "max_tokens": 4096, "max_turns": 8, "reasoning_effort": "low", "request_timeout": 180.0}
MODES = {"fast": {"temperature": 0.0, "seeds": (0,)}, "triage": {"temperature": 0.7, "seeds": (0, 1, 2, 3, 4)}}
# Dev-150 vote runs of grpo-wc-v4/checkpoint-54 on hybrid search_cl (calibration_report.json): by how many of the
# five samples gave the plurality answer, the items, the credit they earned (exact 1.0, one-hop parent 0.5) and their
# exact answers.
DEV150_BY_VOTES = {5: (83, 61.0, 57), 4: (21, 11.0, 11), 3: (29, 9.0, 9), 2: (14, 1.0, 1), 1: (3, 0.5, 0)}
TIERS = {
    "green": ((5,), "The five samples agree."),
    "yellow": ((3, 4), "Most samples agree; check the candidates."),
    "red": ((1, 2), "The samples disagree; manual review recommended."),
}


def validate(payload) -> tuple[str, list[str], str]:
    """(tissue, markers, mode) of an /annotate body. Raises ValueError naming the first field that is malformed."""
    if not isinstance(payload, dict):
        raise ValueError("the body must be a JSON object with tissue, markers and mode")
    tissue = payload.get("tissue")
    tissue = tissue.strip() if isinstance(tissue, str) else ""
    if not tissue or len(tissue) > MAX_TISSUE_CHARS or not TISSUE.fullmatch(tissue):
        raise ValueError(f"tissue must be a non-empty tissue name of at most {MAX_TISSUE_CHARS} characters")
    markers = payload.get("markers")
    if not isinstance(markers, list) or not 1 <= len(markers) <= MAX_MARKERS:
        raise ValueError(f"markers must be a list of 1 to {MAX_MARKERS} gene symbols")
    markers = [gene.strip() if isinstance(gene, str) else "" for gene in markers]
    bad = [gene for gene in markers if len(gene) > MAX_GENE_CHARS or not GENE.fullmatch(gene)]
    if bad:
        raise ValueError(f"markers must be gene symbols (letters, digits, '.', '-', '_'); got {bad[:3]}")
    mode = payload.get("mode", "fast")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {sorted(MODES)}")
    return tissue, markers, mode


def rollout(client: Client, model: str, tissue: str, markers: list[str], seed: int, temperature: float) -> dict:
    """One pass of run_eval.py's tool loop for one cluster, sending the requests run_eval.one sends for the first
    item of a run with this seed. Raises RuntimeError when the model server fails."""
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER.format(tissue=tissue, genes=", ".join(markers))},
    ]
    calls, reasoning, finish, final = [], [], [], None
    try:
        for turn in range(REQUEST["max_turns"]):
            body = {
                "model": model,
                "messages": messages,
                "tools": TOOL_SPECS,
                "temperature": temperature,
                "top_p": REQUEST["top_p"],
                "max_tokens": REQUEST["max_tokens"],
                "seed": request_seed(seed, 0, turn),
                "reasoning_effort": REQUEST["reasoning_effort"],
            }
            choice = client.post(body)["choices"][0]
            message = strip_none(choice["message"])
            finish.append(choice.get("finish_reason"))
            messages.append(message)
            text = message.get("reasoning") or message.get("reasoning_content") or ""
            reasoning.append(CHANNEL_NAMES.sub("", text).strip())
            if message.get("tool_calls"):
                for call in message["tool_calls"]:
                    name, args, result = run_tool(call, item_genes=markers[: CL.MARKER_DEPTH])
                    content = json.dumps(result)[:TOOL_RESULT_CHARS]
                    messages.append({"role": "tool", "tool_call_id": call.get("id"), "content": content})
                    calls.append({"tool": name, "args": args, "result": result})
                continue
            final = message.get("content") or ""
            break
    except TransportError as error:
        raise RuntimeError(f"model server failed: {error}") from error
    pred_id, pred_name = parse_final(final) if final else (None, None)
    cited = list(dict.fromkeys(CITED_GENE.findall(" ".join(reasoning))))
    listed = {gene.upper() for gene in markers}
    return {
        "seed": seed,
        "pred_id": pred_id,
        "pred_name": pred_name,
        "calls": calls,
        "reasoning": "\n".join(part for part in reasoning if part),
        "cited_genes": cited,
        "unlisted_genes": [gene for gene in cited if gene.upper() not in listed],
        "turns": len(finish),
        "finish_reasons": finish,
        "hit_turn_limit": final is None,
    }


def term(cl_id: str) -> dict:
    """Label, definition and released direct is_a parents of a valid CL term, from the vendored cl-basic.obo."""
    return {
        "cl_id": cl_id,
        "label": CL.label(cl_id),
        "definition": CL.TERMS[cl_id].get("def") or "",
        "parents": CL.get_cl_parents(cl_id)["parents"],
    }


def relation(cl_id: str, answer: str | None) -> str:
    """How a candidate term stands to the answer in the released ontology: answer, parent, child, sibling (a
    shared direct parent) or other."""
    if answer is None or not CL.is_valid(cl_id):
        return "other"
    if cl_id == answer:
        return "answer"
    ours, theirs = CL.TERMS[answer]["parents"], CL.TERMS[cl_id]["parents"]
    if cl_id in ours:
        return "parent"
    if answer in theirs:
        return "child"
    return "sibling" if ours & theirs else "other"


def searches(run: dict, answer: str | None) -> list[dict]:
    """The run's search_cl calls with every candidate the model was shown, each tagged with its relation."""
    out = []
    for call in run["calls"]:
        if call["tool"] != "search_cl":
            continue
        result, args = call["result"], call["args"]
        candidates = (
            [{**c, "relation": relation(c["cl_id"], answer)} for c in result] if isinstance(result, list) else []
        )
        out.append(
            {
                "query": args.get("query") if isinstance(args, dict) else None,
                "candidates": candidates,
                "error": result.get("error") if isinstance(result, dict) else None,
            }
        )
    return out


def vote(pred_id: str | None) -> str | None:
    """The term a sample votes for, normalized as the grader normalizes it, or None for no valid CL id."""
    pred = pred_id.strip().replace("_", ":") if isinstance(pred_id, str) else ""
    return CL.normalize(pred) if pred.startswith("CL:") and CL.is_valid(pred) else None


def plurality(votes: list[str | None]) -> list[tuple[str, int]]:
    """(term, votes) ranked by votes, then by the earliest seed that gave the term."""
    counts = Counter(v for v in votes if v)
    return sorted(counts.items(), key=lambda kv: (-kv[1], votes.index(kv[0])))


def confidence(top_votes: int) -> dict:
    """The tier of a plurality answer with this many of five votes, and what such answers earned on dev-150."""
    tier = next((name for name, (counts, _) in TIERS.items() if top_votes in counts), "red")
    counts, advice = TIERS[tier]
    at_count = DEV150_BY_VOTES.get(top_votes)
    in_tier = [DEV150_BY_VOTES[n] for n in counts]
    items = sum(n for n, _, _ in in_tier)
    return {
        "tier": tier,
        "votes": f"{top_votes}/5",
        "advice": advice,
        "dev150_credit_at_these_votes": round(at_count[1] / at_count[0], 4) if at_count else None,
        "dev150_items_at_these_votes": at_count[0] if at_count else 0,
        "dev150_tier_credit": round(sum(c for _, c, _ in in_tier) / items, 4),
        "dev150_tier_exact": round(sum(e for _, _, e in in_tier) / items, 4),
        "dev150_tier_items": items,
    }


def genes(runs: list[dict]) -> dict:
    cited = list(dict.fromkeys(gene for run in runs for gene in run["cited_genes"]))
    unlisted = list(dict.fromkeys(gene for run in runs for gene in run["unlisted_genes"]))
    return {"cited": cited, "unlisted_genes": unlisted, "grounded": not unlisted}


def fast_answer(run: dict) -> dict:
    pred = run["pred_id"] if run["pred_id"] and CL.is_valid(run["pred_id"]) else None
    return {
        "answer": {**term(pred), "model_label": run["pred_name"]} if pred else None,
        "raw_answer": {"cl_id": run["pred_id"], "cell_type": run["pred_name"]},
        "searches": searches(run, pred),
        "parent_lookups": [call for call in run["calls"] if call["tool"] == "get_cl_parents"],
        "genes": genes([run]),
        "reasoning": run["reasoning"],
        "turns": run["turns"],
    }


def triage_answer(runs: list[dict]) -> dict:
    ranked = plurality([vote(run["pred_id"]) for run in runs])
    answer, top_votes = ranked[0] if ranked else (None, 0)
    candidates = {}
    for run in runs:
        for search in searches(run, answer):
            for candidate in search["candidates"]:
                entry = candidates.setdefault(candidate["cl_id"], {**candidate, "samples": 0})
                entry["samples"] += 1
    return {
        "answer": term(answer) if answer else None,
        "votes": f"{top_votes}/5",
        "vote_breakdown": [{"cl_id": t, "label": CL.label(t), "votes": n} for t, n in ranked],
        "no_valid_answer": sum(vote(run["pred_id"]) is None for run in runs),
        "confidence": confidence(top_votes),
        "samples": [
            {"seed": run["seed"], "cl_id": run["pred_id"], "cell_type": run["pred_name"], "turns": run["turns"]}
            for run in runs
        ],
        "candidates": list(candidates.values()),
        "genes": genes(runs),
    }


def annotate(base_url: str, model: str, tissue: str, markers: list[str], mode: str) -> dict:
    """The answer for one cluster from the model served at ``base_url``, run in ``mode`` (fast or triage)."""
    settings = MODES[mode]
    client = Client(SimpleNamespace(base_url=base_url, request_timeout=REQUEST["request_timeout"]), None)
    start = time.monotonic()
    with ThreadPoolExecutor(len(settings["seeds"])) as pool:
        runs = list(
            pool.map(
                lambda seed: rollout(client, model, tissue, markers, seed, settings["temperature"]), settings["seeds"]
            )
        )
    latency = round(time.monotonic() - start, 2)
    body = fast_answer(runs[0]) if mode == "fast" else triage_answer(runs)
    return {
        "mode": mode,
        "tissue": tissue,
        "markers": markers,
        **body,
        "latency_s": latency,
        "sampling": {
            "temperature": settings["temperature"],
            "seeds": list(settings["seeds"]),
            "reasoning_effort": REQUEST["reasoning_effort"],
            "max_turns": REQUEST["max_turns"],
        },
        "ontology_version": CL.DATA_VERSION,
    }
