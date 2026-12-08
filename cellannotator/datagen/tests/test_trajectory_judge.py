import json
from collections import Counter

from cellannotator.datagen import llm_client, sft_v2
from cellannotator.datagen import teacher_justifications as teacher
from cellannotator.datagen import trajectory_judge as judge


def test_judge_fails_closed_and_does_not_expose_noise_positions():
    calls = []

    def complete(key, messages, *, max_tokens, model):
        calls.append((key, model))
        context = json.loads(messages[1]["content"])
        assert "noise_positions" not in context
        assert context["calls"][0]["note"] == "Evidence."
        assert max_tokens >= 1024
        return {"finish_reason": "stop", "content": '{"failed":[]}'}

    class Client:
        pass

    client = Client()
    client.complete = complete
    row = {
        "teacher_revision": "test",
        "messages": [
            {},
            {},
            {"content": "Evidence.", "tool_calls": [{"function": {"name": "search_cl", "arguments": "{}"}}]},
            {"content": "[]"},
            {"content": "{}"},
        ],
    }
    item = {"item_id": "x", "tissue": "test", "genes": ["A", "B"], "noise_positions": [1]}
    verdict = judge.judge_trajectory(client, item, "retry", row)
    assert len(calls) == 2 and all(model == llm_client.JUDGE_MODEL for _, model in calls)
    assert verdict["verdict"] == "reject" and verdict["format_valid"] is False
    assert (
        judge.parse_verdict(
            {"finish_reason": "stop", "content": '{"verdict":"keep","failed":[],"reason":"Sound."}'}, "retry"
        )["verdict"]
        == "keep"
    )


def test_shared_ledger_attribution_and_rates(tmp_path):
    def transport(body):
        assert body["temperature"] == 0
        return {
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            "choices": [
                {
                    "message": {"content": "{}", "reasoning_content": "discard"},
                    "finish_reason": "stop",
                }
            ],
        }

    path = tmp_path / "ledger"
    client = llm_client.BasetenClient(path, transport=transport)
    messages = [{"role": "user", "content": "Test"}]
    client.complete("teacher", messages, max_tokens=50)
    client.complete("judge", messages, max_tokens=50, model=llm_client.JUDGE_MODEL)
    models = judge.model_attribution(client, [{"verdict": "keep"}, {"verdict": "reject"}])
    assert models["teacher"]["api_usage_usd"] == 0.00009
    assert models["judge"]["api_usage_usd"] == 0.000035
    assert models["judge"]["prompt_tokens"] == 100 and models["judge"]["completion_tokens"] == 50
    assert models["judge"]["model"] == models["judge"]["baseten_model_id"] == "openai/gpt-oss-120b"
    assert models["judge"]["verdict_counts"] == {"keep": 1, "reject": 1}
    assert "discard" not in path.read_text()


def test_noise_words_filter_new_notes_and_regenerate():
    item = {
        "item_id": "x",
        "cl_id": "CL:0000765",
        "cl_name": "erythroblast",
        "condition": "noisy",
        "tissue": "liver",
        "genes": ["ALAS2", "HBG2", "DOK3"],
        "noise_positions": [2],
    }
    assert teacher.noise_mentions(item, "DOK3, and `DOK3`.") == ["DOK3"]
    assert not teacher.noise_mentions(item, "DOK30")
    calls = []

    class Client:
        def complete(self, key, messages, **kwargs):
            calls.append(messages)
            assert json.loads(messages[-1]["content"])["eligible_marker_citations"] == ["ALAS2", "HBG2"]
            note = "The `ALAS2` and `HBG2` signal fits erythroblast."
            if len(calls) == 1:
                note += " DOK3 also fits."
            return {"finish_reason": "stop", "content": json.dumps({"note": note})}

    trajectory, error = teacher.make_v2_trajectory(Client(), (item, "single", {"query": "erythroblast"}))
    assert error is None and len(calls) == 2
    assert "DOK3" not in trajectory["messages"][2]["content"]


def test_cache_rejects_injected_gene_notes(tmp_path, monkeypatch):
    monkeypatch.setattr(sft_v2, "OUTPUT", tmp_path)
    full = tmp_path / "full"
    full.mkdir()
    (full / "trajectories.jsonl").write_text(
        json.dumps(
            {
                "item_id": "x",
                "messages": [
                    {},
                    {},
                    {"content": "DOK3 was detected."},
                ],
            }
        )
        + "\n"
    )
    (full / "teacher_cache.jsonl").touch()
    item = {"item_id": "x", "genes": ["DOK3"], "noise_positions": [0]}
    accepted, removed, recovered, dropped = sft_v2.cached_baselines([item])
    assert not accepted and recovered == 0 and dropped == {"x"}
    assert removed == {"stored_noise_citation": 1}


def test_judge_reject_routes_retry_to_single_and_replaces_parent(monkeypatch):
    generated, judged = [], []
    monkeypatch.setattr(sft_v2, "PARENT_TARGET", 1)

    def make(client, task, **kwargs):
        item, kind, _ = task
        generated.append((item["item_id"], kind))
        return {"item_id": item["item_id"]}, None

    def grade(client, item, kind, row):
        judged.append(item["item_id"])
        return {"verdict": "keep" if item["item_id"] == "parent2" else "reject", "format_valid": True}

    monkeypatch.setattr(sft_v2, "make_v2_trajectory", make)
    monkeypatch.setattr(sft_v2, "judge_trajectory", grade)
    retry, parent, second = ({"item_id": iid} for iid in ("retry", "parent1", "parent2"))
    routes = {
        ("retry", "noisy"): [(retry, "retry", {})],
        ("parent", "noisy"): [(parent, "parent", {}), (second, "parent", {})],
        ("single", "clean"): [],
        ("single", "noisy"): [(retry, "single", {})],
    }
    result = sft_v2.complete_pool(None, routes, {}, {}, 1, Counter())
    assert {iid: kind for iid, (kind, _) in result.items()} == {"retry": "single", "parent2": "parent"}
    assert judged == ["retry", "parent1", "parent2"]
    assert generated == [("retry", "retry"), ("parent1", "parent"), ("parent2", "parent"), ("retry", "single")]


def test_parent_ceiling_and_transport_fallbacks_allow_shortfall(monkeypatch):
    monkeypatch.setattr(sft_v2, "PARENT_TARGET", 400)
    generated = []

    def make(client, task, **kwargs):
        item, kind, _ = task
        iid = item["item_id"]
        generated.append((iid, kind))
        if kind == "parent" and iid == "a":
            raise llm_client.TemporaryAPIError("exhausted teacher transport retries")
        if kind == "parent" and iid == "c":
            return None, "first_internal_field"
        if kind == "single" and iid == "e":
            return None, "first_marker_count"
        return {"item_id": iid}, None

    def grade(client, item, kind, row):
        if item["item_id"] == "b":
            raise llm_client.TemporaryAPIError("exhausted judge transport retries")
        return {"verdict": "keep", "format_valid": True}

    monkeypatch.setattr(sft_v2, "make_v2_trajectory", make)
    monkeypatch.setattr(sft_v2, "judge_trajectory", grade)
    items = {iid: {"item_id": iid} for iid in "abcde"}
    routes = {
        ("retry", "noisy"): [],
        ("parent", "noisy"): [(items[iid], "parent", {}) for iid in "abcd"],
        ("single", "clean"): [],
        ("single", "noisy"): [(items[iid], "single", {}) for iid in "bce"],
    }
    cached = {"a": {"item_id": "a", "cached": True}}
    outcomes, rejections = Counter(), []
    chosen = sft_v2.complete_pool(None, routes, cached, {}, 1, outcomes, rejections=rejections)
    assert {iid: kind for iid, (kind, _) in chosen.items()} == {
        "a": "single",
        "b": "single",
        "c": "single",
        "d": "parent",
    }
    assert ("a", "single") not in generated and ("d", "single") not in generated
    counts = sft_v2.production_counts(chosen, outcomes, rejections, {"b", "e"})
    assert counts["parent_candidates"] == {
        "tried": 4,
        "kept": 1,
        "not_kept": 3,
        "not_kept_by_reason": {
            "teacher_transport_failure": 1,
            "judge_transport_failure": 1,
            "first_internal_field": 1,
        },
        "not_kept_by_category": {"transport_failure": 2, "filter": 1},
        "fell_back_to_single": 3,
    }
    assert counts["noise_filtered_cache"] == {"dropped": 2, "new_single_notes": 1, "left_out": 1}
    assert counts["new_single_search_left_out"] == 1


def test_internal_fields_are_rejected_but_normal_prose_is_allowed():
    genes = ["HBG2"]
    for name in ("next_search", "displayed_genes", "eligible_marker_citations", "prefers_next", '"verdict":'):
        assert teacher.note_format_error(f"The note contains {name}.", genes, "second") == "second_internal_field"
    assert teacher.note_format_error("The query and tissue support an erythroid hypothesis.", genes, "first") is None
    assert judge.PROMPT_SHA256 == "33ab383d9c8dab53e34634340239baf4e1335ed3d659cad5f3b3115611fd301a"
