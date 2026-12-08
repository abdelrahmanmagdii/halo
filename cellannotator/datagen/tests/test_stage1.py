import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from urllib.error import HTTPError, URLError

import pytest
from cellannotator.datagen import anchors, llm_client, sft_rows, sft_v2, sft_views
from cellannotator.datagen import teacher_justifications as teacher


def test_frozen_views_match_eval_conditions_and_cap():
    clusters = sft_views.load_train()
    views = sft_views.build_views(clusters)
    assert len(clusters) == 1467
    assert len(views) == 7866
    assert Counter(v["condition"] for v in views) == {"clean": 3933, "noisy": 3933}
    assert max(Counter(v["cl_id"] for v in views).values()) == 90
    markers = {sft_views.cluster_id(c): set(c["markers"]) for c in clusters}
    for view in views:
        marker_set = markers[sft_views.cluster_id(view)]
        noise = [position for position, gene in enumerate(view["genes"]) if gene not in marker_set]
        assert len(set(view["genes"])) == 15
        assert noise == view.get("noise_positions", [])
        assert len(noise) == (0 if view["condition"] == "clean" else 3)


def test_frozen_views_exclude_augmented_heldout_marker_matches():
    views = sft_views.load_views()
    assert len(views) == 7865
    assert "e3b27cc0ff70d61b" not in {row["item_id"] for row in views}


def test_v2_split_keeps_collections_whole_and_preserves_frozen_labels():
    views, grpo, report = sft_v2.split_data()
    assert report["splits"]["grpo"]["datasets"] == 19
    assert report["splits"]["sft"]["datasets"] == 135
    assert len(grpo) == len({row["item_id"] for row in grpo}) == 700
    assert Counter(row["condition"] for row in grpo) == {"clean": len(grpo) // 2, "noisy": len(grpo) // 2}
    assert not ({row["collection_id"] for row in views} & {row["collection_id"] for row in grpo})
    assert all(not any(pair.values()) for pair in report["overlap"].values())
    frozen = sft_views.read_jsonl(sft_views.OUTPUT / "views.jsonl")
    lost = sorted({row["cl_id"] for row in frozen} - {row["cl_id"] for row in views})
    assert report["label_coverage"]["lost_sft_labels"] == lost
    assert not lost
    train = sft_views.read_jsonl(sft_views.ITEMS / "train_clusters.jsonl")
    _, grpo_reversed, _ = sft_v2.partition(reversed(train), reversed(frozen))
    assert grpo_reversed == set(report["splits"]["grpo"]["collection_ids"])
    clusters = {sft_views.cluster_id(row) for row in grpo}
    assert len(clusters) == 172
    assert clusters == {
        sft_views.cluster_id(row) for row in train if row["fine"] and row["collection_id"] in grpo_reversed
    }
    assert {row["item_id"] for row in grpo} <= {row["item_id"] for row in frozen}
    schemas = {row["condition"]: set(row) for row in sft_views.read_jsonl(sft_views.ITEMS / "dev_items.jsonl")}
    assert all(set(row) == schemas[row["condition"]] for row in grpo)


def test_dry_sample_balances_conditions_with_distinct_clusters():
    views = [
        {"condition": condition, "dataset_id": str(cluster), "cl_id": "CL:0000001"}
        for cluster in range(60)
        for condition in ("clean", "noisy")
    ]
    picked = teacher.dry_sample(views, 50)
    assert Counter(row["condition"] for row in picked) == {"clean": 25, "noisy": 25}
    assert len({sft_views.cluster_id(row) for row in picked}) == 50


@pytest.mark.parametrize("field", ["datasets", "collections"])
def test_split_leakage(field):
    manifest = {key: {split: [split] for split in ("train", "dev", "eval")} for key in ("datasets", "collections")}
    train = [{"dataset_id": "train", "collection_id": "train", "cl_id": "CL:0000001"}]
    holdouts = {
        split: [{"dataset_id": split, "collection_id": split, "cl_id": "CL:0000001"}] for split in ("dev", "eval")
    }
    sft_views.validate_split(manifest, train, holdouts)
    manifest[field]["dev"].append("train")
    with pytest.raises(ValueError, match="overlap"):
        sft_views.validate_split(manifest, train, holdouts)


def test_split_rejects_duplicate_cluster_and_mislabeled_holdout():
    manifest = {key: {split: [split] for split in ("train", "dev", "eval")} for key in ("datasets", "collections")}
    train = [{"dataset_id": "train", "collection_id": "train", "cl_id": "CL:0000001"}]
    with pytest.raises(ValueError, match="duplicate training cluster"):
        sft_views.validate_split(manifest, train * 2, {"dev": [], "eval": []})
    with pytest.raises(ValueError, match="overlap"):
        sft_views.validate_split(manifest, train, {"dev": [{**train[0], "collection_id": "dev"}], "eval": []})


@pytest.mark.parametrize("hallucinated", ["TP53", "`TP53`", "`MADEUP123`", "`Tp53`", "Tp53-positive"])
def test_filters_unshown_genes(hallucinated):
    valid = {
        "sentences": ["`MS4A1` supports B lineage.", "The tissue is consistent with this interpretation."],
        "query": "B cell",
    }
    assert teacher.parse_draft(valid, ["MS4A1"])[1] is None
    valid["sentences"][1] = f"{hallucinated} also supports this interpretation."
    assert teacher.parse_draft(valid, ["MS4A1"])[1] == "gene_filter"


def completion(content="{}"):
    return {
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
    }


PROMPT = [{"role": "user", "content": "Hello"}]


def test_client_resumes_across_processes_and_trims_partial_write(tmp_path):
    path = tmp_path / "cache.jsonl"
    calls = []
    client = llm_client.BasetenClient(path, transport=lambda body: calls.append(body) or completion())
    output = client.complete("a", PROMPT, max_tokens=25)
    with path.open("ab") as handle:
        handle.write(b'{"unfinished"')
    resumed = llm_client.BasetenClient(path, transport=lambda body: pytest.fail("cache miss"))
    assert resumed.complete("a", PROMPT, max_tokens=25) == output
    assert resumed.stats()["spent_upper_usd"] == 0.000009
    assert resumed.stats()["attempts"] == 1 and calls[0]["max_tokens"] == 25
    with pytest.raises(llm_client.APIError, match="request changed"):
        resumed.complete("a", PROMPT, max_tokens=26)


def test_client_reserves_before_retry_and_restart(tmp_path):
    path = tmp_path / "cache.jsonl"
    calls = []

    def timeout(body):
        calls.append(body)
        raise URLError("ambiguous failure")

    for _ in range(2):
        client = llm_client.BasetenClient(path, cap_usd="0.0002", transport=timeout, pause=lambda _: None)
        with pytest.raises(llm_client.SpendLimit):
            client.complete("a", PROMPT, max_tokens=25)
    assert len(calls) == 1
    assert 0 < client.stats()["spent_upper_usd"] < 0.0002
    with pytest.raises(ValueError, match="at most"):
        llm_client.BasetenClient(path, cap_usd="20.01", full=True, transport=timeout)


def test_client_parallel_requests_release_ledger_lock_while_in_flight(tmp_path):
    barrier = Barrier(2)

    def post(body):
        barrier.wait(timeout=5)
        return completion()

    client = llm_client.BasetenClient(tmp_path / "cache.jsonl", transport=post)
    with ThreadPoolExecutor(2) as pool:
        pending = [pool.submit(client.complete, item, PROMPT, max_tokens=25) for item in ("a", "b")]
        assert [f.result()["prompt_tokens"] for f in pending] == [10, 10]
    assert client.stats()["attempts"] == 2
    assert client.stats()["spent_upper_usd"] == 0.000018


def test_client_cap_includes_concurrent_in_flight_reservations(tmp_path):
    entered, release = Event(), Event()

    def post(body):
        entered.set()
        assert release.wait(timeout=5)
        return completion()

    client = llm_client.BasetenClient(tmp_path / "cache.jsonl", cap_usd="0.0002", transport=post)
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(client.complete, "a", PROMPT, max_tokens=25)
        try:
            assert entered.wait(timeout=5)
            with pytest.raises(llm_client.SpendLimit):
                client.complete("b", PROMPT, max_tokens=25)
        finally:
            release.set()
        assert pending.result()["prompt_tokens"] == 10
    assert client.stats()["attempts"] == 1


def test_matching_old_cache_hits_do_not_count_as_new_spend(tmp_path):
    previous = tmp_path / "dry.jsonl"
    old = llm_client.BasetenClient(previous, transport=lambda _: completion())
    result = old.complete("a", PROMPT, max_tokens=25)
    fresh = llm_client.BasetenClient(
        tmp_path / "full.jsonl", reuse=previous, transport=lambda _: pytest.fail("matching cache was ignored")
    )
    assert fresh.complete("a", PROMPT, max_tokens=25) == result
    assert fresh.stats()["imported_cache_hits"] == 1
    assert fresh.stats()["spent_upper_usd"] == 0


def test_provider_reported_cached_tokens_use_discount_for_usage_total(tmp_path):
    response = completion()
    response["usage"]["prompt_tokens_details"] = {"cached_tokens": 5}
    client = llm_client.BasetenClient(tmp_path / "cache.jsonl", transport=lambda _: response)
    client.complete("a", PROMPT, max_tokens=25)
    assert client.stats()["spent_upper_usd"] == 0.000009
    assert client.stats()["api_usage_usd"] == 0.000007535


def test_rate_limit_retries_reserve_budget_and_respect_retry_after(tmp_path):
    waits = []
    calls = 0

    def post(_):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise HTTPError(llm_client.URL, 429, "rate limited", {"Retry-After": "12"}, None)
        return completion()

    client = llm_client.BasetenClient(tmp_path / "cache.jsonl", transport=post, pause=waits.append)
    client.complete("a", PROMPT, max_tokens=25)
    assert waits == [12]
    assert client.stats()["unreconciled_attempts"] == 1
    assert client.stats()["api_usage_usd"] == 0.000009
    assert client.stats()["spent_upper_usd"] > 0.000009


@pytest.mark.parametrize("response_count", [None, 26])
def test_client_halts_on_unverifiable_provider_usage(tmp_path, response_count):
    response = completion()
    response["usage"]["completion_tokens"] = response_count
    client = llm_client.BasetenClient(tmp_path / "cache.jsonl", transport=lambda _: response)
    with pytest.raises(llm_client.APIError, match="usage"):
        client.complete("a", PROMPT, max_tokens=25)
    with pytest.raises(llm_client.APIError, match="halted"):
        client.complete("b", PROMPT, max_tokens=25)
    assert client.stats()["attempts"] == 1


def sample_trajectory(initial_query, recovery=None):
    output = [
        {
            "sentences": ["`MS4A1` supports B lineage.", "The tissue is consistent with a B cell."],
            "query": initial_query,
        }
    ]
    if recovery:
        output.append(recovery)

    class FakeClient:
        def complete(self, item_id, messages, *, max_tokens):
            return {"content": json.dumps(output.pop(0)), "finish_reason": "stop"}

    item = {
        "item_id": "example",
        "cl_id": "CL:0000236",
        "cl_name": "B cell",
        "tissue": "blood",
        "genes": ["MS4A1"],
        "condition": "clean",
    }
    return teacher.make_trajectory(FakeClient(), item, extra_recovery=False)


def test_real_tool_trajectory_with_recovery():
    note = "The first search returned liver candidates, while `MS4A1` suggests a lymphoid search."
    row, reason = sample_trajectory("hepatocyte", {"note": note})
    assert reason is None
    assert "CL:0000236" not in row["messages"][3]["content"]
    assert row["messages"][4]["content"] == note
    assert "CL:0000236" in row["messages"][5]["content"]
    final = json.loads(row["messages"][-1]["content"])
    assert final["cl_id"] == "CL:0000236"
    assert row["messages"][-1]["thinking"] == ""
    rows = list(sft_rows.assistant_rows(row))
    assert [r["turn"] for r in rows] == ["search_cl", "search_cl", "answer"]
    assert [len(r["messages"]) for r in rows] == [3, 5, 7]


def test_assembly_keeps_only_current_call_content_and_serializes_tool_results_like_eval():
    row, reason = sample_trajectory("hepatocyte", {"note": "The lung evidence warrants a more specific search."})
    assert reason is None
    response = {"result": "β" * 6000}
    original = json.dumps(response, ensure_ascii=False)
    row["messages"][3]["content"] = original
    first, recovery, final = sft_rows.assistant_rows(row)
    assert first["messages"][-1]["content"] == row["messages"][2]["content"]
    assert recovery["messages"][-1]["content"] == row["messages"][4]["content"]
    assert final["messages"][-1]["thinking"] == ""
    for assembled in (recovery, final):
        assert "content" not in assembled["messages"][2]
        assert assembled["messages"][2]["tool_calls"] == row["messages"][2]["tool_calls"]
        assert assembled["messages"][3]["content"] == json.dumps(response)[:5000]
    assert "content" not in final["messages"][4]
    assert row["messages"][2]["content"]
    assert row["messages"][3]["content"] == original


def test_recovery_refines_missed_search_and_uses_only_observed_parent_ids():
    result = teacher.recovery_call("hepatocyte", {"CL:0000182": "hepatocyte"}, "CL:0000236", "B cell", ["MS4A1"])
    assert result == ("search_cl", {"query": "B cell"})
    result = teacher.recovery_call("B cell", {"CL:0000236": "B cell"}, "CL:0000236", "B cell", ["MS4A1"])
    assert result == ("get_cl_parents", {"cl_id": "CL:0000236"})


@pytest.mark.parametrize(
    ("note", "reason"),
    [
        ("Check the broader group suggested by `TP53`.", "gene_filter"),
        ("Check the recorded parent of CL:9999999.", "unshown_recovery_term"),
        ("The result is broad. More detail is needed.", "invalid_recovery"),
    ],
)
def test_recovery_rejects_ungrounded_or_multisentence_text(note, reason):
    row, rejected = sample_trajectory("hepatocyte", {"note": note})
    assert row is None and rejected == reason


@pytest.mark.parametrize(
    ("phrase", "reason"),
    [
        ("gold", "meta_leak"),
        ("TARGET CELL TYPE", "meta_leak"),
        ("ground truth", "meta_leak"),
        ("supplied", "meta_leak"),
        ("refined option", "meta_leak"),
        ("the target", "meta_leak"),
        ("provided parent", "meta_leak"),
        ("CL:0000236", "unshown_recovery_term"),
        ("golden", None),
        ("marigold", None),
    ],
)
def test_initial_analysis_checks_gold_as_a_word_and_rejects_hidden_annotation_context(phrase, reason):
    draft = {"sentences": [f"`MS4A1` supports B lineage ({phrase}).", "The tissue is consistent."], "query": "B cell"}
    assert teacher.parse_draft(draft, ["MS4A1"])[1] == reason


def test_followup_analysis_can_cite_only_earlier_visible_ids():
    note = "Check the recorded parent of CL:0000236."
    assert teacher.parse_recovery({"note": note}, [], {"CL:0000236": "B cell"}) == (note, None)
    assert teacher.parse_recovery({"note": note}, [], {})[1] == "unshown_recovery_term"
    assert teacher.parse_recovery({"note": "The ground truth is uncertain."}, [], {})[1] == "meta_leak"


def test_gene_symbols_are_exempt_as_words_of_visible_names_in_any_phrasing():
    label = "CD4-positive, alpha-beta T cell"
    note = "The CD4-positive alpha-beta T cell hit is consistent with `TRAC`."
    kwargs = {"require_citation": True, "symbols": {"CD4", "TRAC", "FOXP3", "CD25"}}
    assert teacher.has_unshown_genes(note, ["TRAC"], **kwargs)
    assert not teacher.has_unshown_genes(note, ["TRAC"], ontology_names=[label], **kwargs)
    for symbol in ("FOXP3", "CD25"):
        assert teacher.has_unshown_genes(
            note + f" The panel expresses {symbol}.", ["TRAC"], ontology_names=[label], **kwargs
        )
    assert not teacher.has_unshown_genes(
        "A CD4 T cell is plausible with `TRAC`.", ["TRAC"], ontology_names=[label], **kwargs
    )
    assert teacher.has_unshown_genes(
        "A CD4 T cell is plausible with `TRAC`.", ["TRAC"], ontology_names=["CD40-positive cell"], **kwargs
    )
    assert teacher.has_unshown_genes(f"The {label} hit needs a check.", ["TRAC"], ontology_names=[label], **kwargs)


@pytest.mark.parametrize("disallowed", ["`CD4`", "`CD4-positive, alpha-beta T cell`", "`CD4-positive`"])
def test_v2_backticks_allow_only_displayed_gene_symbols(disallowed):
    note = f"Consider a CD4-positive, alpha-beta T cell with `TRAC` and {disallowed}."
    assert teacher.invalid_backticks(note, ["TRAC"])
    assert teacher.has_unshown_genes(note, ["TRAC"], ontology_names=["CD4-positive, alpha-beta T cell"])
    assert not teacher.invalid_backticks("Consider a CD4-positive cell with `TRAC`.", ["TRAC"])


def test_v2_parent_blind_note_rejects_hidden_child_or_parent():
    item = {
        "item_id": "test",
        "cl_id": "CL:0000236",
        "cl_name": "B cell",
        "tissue": "blood",
        "genes": ["MS4A1"],
        "condition": "clean",
    }
    route = {"query": "memory lymphocyte", "parent": {"label": "mature lymphocyte"}}
    for hidden in ("B-cell", "mature lymphocyte"):
        calls = []

        class Client:
            def complete(self, key, messages, **kwargs):
                calls.append(json.loads(messages[-1]["content"]))
                note = f"The `MS4A1` evidence points to a {hidden}, so I would test the memory lymphocyte hypothesis."
                return {"content": json.dumps({"note": note}), "finish_reason": "stop"}

        assert teacher.make_v2_trajectory(Client(), (item, "parent", route)) == (None, "first_names_hidden_label")
        assert calls == [{"tissue": "blood", "marker_genes": ["MS4A1"], "query": "memory lymphocyte"}] * 2


def test_v2_first_note_requires_query_and_allows_single_to_name_its_label():
    item = {"cl_id": "CL:0000236", "cl_name": "B cell", "genes": ["MS4A1", "CD79A"]}
    route = {"query": "B cell"}
    assert teacher.first_note_error("The `MS4A1` panel supports testing this hypothesis.", item, "single", route) == (
        "first_omits_query"
    )
    assert (
        teacher.first_note_error(
            "The `MS4A1` and `CD79A` evidence supports testing the B cell hypothesis.", item, "single", route
        )
        is None
    )


def test_v2_first_note_rejects_subtype_specific_evidence():
    kind = "parent"
    item = {"cl_id": "CL:0000171", "cl_name": "pancreatic A cell", "genes": ["CRYBA2", "CHGA", "CHGB"]}
    route = {"query": "type B pancreatic cell"}
    if kind == "parent":
        route["parent"] = {"label": "pancreatic endocrine cell"}
    note = "The subtype-specific `CRYBA2` marker supports testing a type B pancreatic cell hypothesis."
    assert teacher.first_note_error(note, item, kind, route) == "first_requires_lineage_evidence"
    for note in (
        "Markers `CHGA` and `CHGB` support an endocrine islet lineage, so I would test type B pancreatic cell.",
        "In islet tissue, `CHGA` and `CHGB` fit an endocrine compartment and make type B pancreatic cell worth testing.",
    ):
        assert teacher.first_note_error(note, item, kind, route) is None


def test_v2_marker_count_limits_both_notes():
    genes = ["MS4A1", "CD79A", "CD79B", "CD19", "CD22"]
    item = {"cl_id": "CL:0000236", "cl_name": "B cell", "genes": genes}
    route = {"query": "B cell"}
    all_markers = ", ".join(f"`{gene}`" for gene in genes)
    too_many = f"The B cell hypothesis is supported by {all_markers}."
    assert teacher.first_note_error("The `MS4A1` signal fits a B cell.", item, "single", route) == "first_marker_count"
    assert teacher.first_note_error(too_many, item, "single", route) == "first_too_many_markers"
    assert teacher.note_format_error(too_many, genes, "second") == "second_too_many_markers"


def test_v2_retry_note_names_the_refinement_and_cites_evidence_for_it():
    genes, query = ["HBG2"], "erythroblast"
    assert (
        teacher.retry_note_error("The `HBG2` signal warrants another search.", genes, query)
        == "second_omits_next_query"
    )
    assert (
        teacher.retry_note_error(
            "The `HBG2` signal matters. I would search for erythroblast because it fits.", genes, query
        )
        == "second_missing_refinement_marker"
    )
    assert (
        teacher.retry_note_error(
            "I would search for erythroblast because `HBG2` supports erythroid differentiation.", genes, query
        )
        is None
    )
    assert (
        teacher.retry_note_error(
            "The panel includes contractile `CNN1` and `MYL9` that also fit myofibroblast cell.",
            ["CNN1", "MYL9"],
            "myofibroblast cell",
        )
        is None
    )
    assert (
        teacher.retry_note_error(
            "`HBG2` supports erythroid differentiation. This evidence favors erythroblast.", genes, query
        )
        is None
    )


def real_miss_fixture():
    item = {
        "item_id": "example",
        "cl_id": "CL:0000765",
        "cl_name": "erythroblast",
        "genes": ["ALAS2", "HBG2"],
        "condition": "noisy",
        "tissue": "liver",
    }
    args = {"query": "hepatocyte"}
    hits = teacher.TOOLS["search_cl"](**args)
    route = {
        "first_args": args,
        "first_result": sft_v2.wire(hits),
        "hits": hits,
        "first_query_kind": "exact CL name: another CL term off gold's lineage",
    }
    return item, route


def test_v2_real_miss_trains_only_second_call_and_answer():
    item, route = real_miss_fixture()
    note = "The hepatic hits do not explain the displayed erythroid markers `ALAS2` and `HBG2`, which make erythroblasts worth testing."

    class Client:
        def complete(self, key, messages, *, max_tokens):
            assert key == f"example:{teacher.V2_TEACHER_REVISION}:retry:second:0"
            assert max_tokens == 320
            assert json.loads(messages[-1]["content"]) == {
                "tissue": "liver",
                "marker_genes": item["genes"],
                "first_query": "hepatocyte",
                "first_results": route["first_result"],
                "next_search": "erythroblast",
            }
            return {"content": json.dumps({"note": note}), "finish_reason": "stop"}

    trajectory, error = teacher.make_v2_trajectory(Client(), (item, "retry", route))
    assert error is None and trajectory["trained_assistant_turns"] == [2, 3]
    assert "content" not in trajectory["messages"][2]
    assert trajectory["messages"][3]["content"] == route["first_result"]
    rows = sft_v2.check_trajectory(item, "retry", trajectory, route)
    assert [row["turn"] for row in rows] == ["search_cl", "answer"]
    assert [row["row_id"].rsplit(":", 1)[1] for row in rows] == ["4", "6"]
    for row in rows:
        assert "content" not in row["messages"][2]
        assert row["messages"][3]["content"] == route["first_result"]


def test_v2_real_miss_skip_allows_single_search_fallback(monkeypatch):
    item, route = real_miss_fixture()

    class Client:
        def complete(self, key, messages, **kwargs):
            if ":retry:" in key:
                assert "only generic lineage" in messages[0]["content"]
                value = {"skip": True}
            else:
                value = {"note": "`ALAS2` and `HBG2` support an erythroblast hypothesis."}
            return {"content": json.dumps(value), "finish_reason": "stop"}

    single = (item, "single", {"query": item["cl_name"]})
    routes = {
        ("retry", "noisy"): [(item, "retry", route)],
        ("parent", "noisy"): [],
        ("single", "clean"): [],
        ("single", "noisy"): [single],
    }
    monkeypatch.setattr(sft_v2, "PARENT_TARGET", 0)
    outcomes = Counter()
    chosen = sft_v2.complete_pool(Client(), routes, {}, {}, 1, outcomes)
    assert outcomes["retry", "retry_not_supported"] == 1
    assert chosen[item["item_id"]][0] == "single"
    assert len(list(sft_rows.assistant_rows(chosen[item["item_id"]][1]))) == 2
    cached = chosen[item["item_id"]][1]
    routes["single", "noisy"] = []
    assert sft_v2.complete_pool(Client(), routes, {item["item_id"]: cached}, {}, 1, Counter()) == chosen


@pytest.mark.parametrize(
    "phrase",
    [
        "correct label",
        "correct answer",
        "correct type",
        "true label",
        "true type",
        "true identity",
        "actual label",
        "actual type",
        "should have searched",
        "annotated as",
        "annotation",
    ],
)
def test_real_miss_filter_rejects_hindsight(phrase):
    note = f"The {phrase} is erythroblast based on `ALAS2` and `HBG2`."
    assert teacher.real_miss_note_error(note, ["ALAS2", "HBG2"], "erythroblast", []) == "second_meta_leak"


def test_v2_regenerates_long_and_overcited_notes_with_reason():
    genes = ["MS4A1", "CD79A", "CD79B", "CD19", "CD22"]
    item = {
        "item_id": "test",
        "cl_id": "CL:0000236",
        "cl_name": "B cell",
        "tissue": "blood",
        "genes": genes,
        "condition": "clean",
    }
    notes = [
        "B cells fit " + ("very " * 105) + "`CD19` and `CD22`.",
        "B cells fit " + ", ".join(f"`{gene}`" for gene in genes) + ".",
        "B cells fit `CD19` and `CD22`.",
    ]
    prompts, records = [], []

    class Client:
        def complete(self, key, messages, **kwargs):
            prompts.append(messages[0]["content"])
            return {"content": json.dumps({"note": notes[len(prompts) - 1]}), "finish_reason": "stop"}

    trajectory, error = teacher.make_v2_trajectory(
        Client(),
        (item, "single", {"query": "B cell"}),
        record_regeneration=lambda *parts: records.append(parts),
    )
    assert error is None and trajectory["messages"][2]["content"] == notes[-1]
    assert "exceeded 550 characters" in prompts[1] and "more than four markers" in prompts[2]
    assert [row[-1] for row in records] == ["first_note_too_long", "first_too_many_markers"]
    assert teacher.note_format_error("x" * 550, genes, "first") is None


def test_v2_caps_each_label_and_prefers_distinct_clusters():
    misses = [
        {"item_id": str(idx), "gold_id": "A", "dataset_id": str(idx % 6), "tissue": "liver"} for idx in range(24)
    ]
    selected = list(sft_v2.capped_misses(misses))
    assert len(selected) == len({sft_v2.miss_cluster(row) for row in selected}) == 5
    assert selected == list(sft_v2.capped_misses(reversed(misses)))


def test_v2_dry_run_reports_each_kind_and_rejection_category():
    rejected = [
        {"kind": "retry", "category": sft_v2.rejection_category(reason)}
        for reason in (
            "retry_not_supported",
            "second_token_limit",
            "second_missing_refinement_marker",
        )
    ]
    tasks = [(None, "retry", None)] * 3 + [(None, "parent", None)]
    counts = sft_v2.dry_counts_by_kind(tasks, {"cached": ["single", {}]}, {"single": 1, "parent": 1}, rejected)
    assert counts["retry"] == {
        "tried": 3,
        "accepted": 0,
        "rejected": 3,
        "rejections_by_category": {
            "teacher_skip": 1,
            "mechanical": 1,
            "filter": 1,
        },
    }
    assert counts["single"]["accepted"] == counts["parent"]["accepted"] == 1


def test_v2_full_seed_uses_only_sixth_run_without_aggregate_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(sft_v2, "STATE", tmp_path)
    (tmp_path / "dry_run_5.json").write_text("{}")
    with pytest.raises(ValueError, match="requires dry_run_6.json"):
        sft_v2.load_dry_seed()
    dry = {
        "summary": {"teacher_revision": teacher.V2_TEACHER_REVISION, "accepted_views": {"single": 1}},
        "accepted": {"only": ["single", {}]},
    }
    path = tmp_path / "dry_run_6.json"
    path.write_text(json.dumps(dry))
    assert sft_v2.load_dry_seed() == dry
    dry["accepted"]["older"] = ["retry", {"teacher_revision": "v2r3"}]
    path.write_text(json.dumps(dry))
    with pytest.raises(ValueError, match="older teacher revision"):
        sft_v2.load_dry_seed()


def test_v2_siblings_require_human_tissue_and_a_specific_shared_parent():
    species = next(cid for cid, term in sft_v2.CL.TERMS.items() if term["name"] == "Caenorhabditis hypodermal cell")
    gold, amacrine, parent = "CL:0000745", "CL:0000561", "CL:0004001"
    human = {gold, amacrine, species, "CL:0000182"}
    children = {parent: {gold, amacrine, species}, "CL:0000066": human}
    assert sft_v2.tissue_siblings(gold, parent, children, human) == {amacrine}
    assert not sft_v2.tissue_siblings(gold, parent, children, {gold})
    assert not sft_v2.tissue_siblings(gold, "CL:0000066", children, human)


def test_v2_dry_sample_uses_new_labels_and_preserves_mix():
    views = [{"item_id": str(i), "cl_id": str(i), "tissue_general": str(i % 4)} for i in range(36)]
    prior = {
        "accepted": {str(i): ["single", {}] for i in range(16)},
        "summary": {"rejections": [{"item_id": str(i)} for i in range(16, 20)]},
    }
    kinds = (
        ["exact CL name: another CL term off gold's lineage"] * 10
        + ["exact CL name: a sibling of gold"] * 3
        + [
            "exact CL name: gold's child",
            "exact CL name: gold's parent",
            "free text: shares a word with the gold label",
        ]
    )
    routes = {
        ("retry", "noisy"): [
            (row, "retry", {"first_query_kind": kind}) for row, kind in zip(views[20:], kinds, strict=True)
        ]
    }
    selected = sft_v2.dry_selection(routes, prior, {row["item_id"]: row for row in views})
    assert len(selected) == len({row["cl_id"] for row, _, _ in selected}) == 16
    assert min(int(row["cl_id"]) for row, _, _ in selected) == 20


def test_v2_parent_justifies_the_lookup_and_only_outputs_the_two_answer_keys():
    calls = []
    item = {
        "item_id": "test",
        "cl_id": "CL:0000745",
        "cl_name": "retina horizontal cell",
        "tissue": "retina",
        "genes": ["HRAS", "GNAS", "DOK3"],
        "condition": "noisy",
        "noise_positions": [2],
    }
    route = {
        "query": "amacrine cell",
        "candidate": {"cl_id": "CL:0000561", "label": "amacrine cell"},
        "parent": {"cl_id": "CL:0004001", "label": "local interneuron"},
    }
    rationale = "The broad `HRAS` signal does not distinguish retinal subtypes, so check the candidate's parent."

    class Client:
        def complete(self, key, messages, **kwargs):
            calls.append(json.loads(messages[-1]["content"]))
            note = (
                "The `HRAS` and `GNAS` panel warrants testing an amacrine cell hypothesis in retina."
                if len(calls) == 1
                else rationale
            )
            return {"content": json.dumps({"note": note}), "finish_reason": "stop"}

    trajectory, reason = teacher.make_v2_trajectory(Client(), (item, "parent", route))
    assert reason is None
    assert calls[0] == {
        "tissue": "retina",
        "marker_genes": ["HRAS", "GNAS", "DOK3"],
        "query": "amacrine cell",
        "eligible_marker_citations": ["HRAS", "GNAS"],
    }
    assert "local interneuron" not in json.dumps(calls[1])
    assert trajectory["messages"][4]["content"] == rationale
    answer = json.loads(trajectory["messages"][-1]["content"])
    assert answer == {"cell_type": "local interneuron", "cl_id": "CL:0004001"}
    assert trajectory["messages"][-1]["thinking"] == ""
    sft_v2.check_trajectory(item, "parent", trajectory)
    trajectory["messages"][-1]["content"] = json.dumps({**answer, "rationale": rationale})
    with pytest.raises(ValueError, match="two final answer keys"):
        sft_v2.check_trajectory(item, "parent", trajectory)


def test_assembly_mixes_anchors_and_checks_call_ids():
    trajectory, reason = sample_trajectory("B cell")
    assert reason is None
    trajectories = [{**trajectory, "item_id": str(i)} for i in range(22)]
    seed = {"messages": [{"role": "user", "content": "A"}, {"role": "assistant", "content": "B"}], "tools": None}
    pools = [[{**seed, "item_id": str(i), "source": source} for i in range(4)] for source in ("ultrachat", "hermes")]
    rows = sft_rows.assemble(trajectories, pools)
    assert len(rows) == 50
    assert {r["reasoning_effort"] for r in rows} == {"low"}
    assert all(json.loads(r["tools"]) == trajectory["tools"] for r in rows if r["source"] == "cellannotator")
    assert all(json.loads(r["tools"]) is None for r in rows if r["source"] != "cellannotator")
    assert sum(r["source"] != "cellannotator" for r in rows) == 6
    broken = trajectory["messages"]
    broken[3]["tool_call_id"] = "wrong"
    with pytest.raises(ValueError, match="no matching"):
        list(sft_rows.assistant_rows(trajectory))


def test_final_audit_rejects_leaked_panels_and_verifies_saved_prompt(tmp_path):
    view = {
        "item_id": "accepted",
        "dataset_id": "train",
        "collection_id": "train",
        "cl_id": "CL:0000236",
        "tissue": "blood",
        "genes": [f"G{i}" for i in range(15)],
    }
    prompt = teacher.USER.format(tissue=view["tissue"], genes=", ".join(view["genes"]))
    trajectory = {
        "item_id": view["item_id"],
        "messages": [
            {"role": "system", "content": teacher.SYSTEM},
            {"role": "user", "content": prompt},
        ],
    }
    for split in ("dev", "eval"):
        sft_views.write_jsonl(tmp_path / f"{split}_items_all.jsonl", [])
    assert not any(sft_rows.audit_leakage([trajectory], [view], tmp_path)["dev"].values())
    sft_views.write_jsonl(
        tmp_path / "eval_items_all.jsonl",
        [
            {
                **view,
                "item_id": "held",
                "dataset_id": "eval",
                "collection_id": "eval",
                "genes": [*view["genes"][:-1], "G99"],
            }
        ],
    )
    with pytest.raises(ValueError, match="near_duplicate_panels"):
        sft_rows.audit_leakage([trajectory], [view], tmp_path)
    trajectory["messages"][1]["content"] = "wrong marker panel"
    with pytest.raises(ValueError, match="differs from the frozen view"):
        sft_rows.audit_leakage([trajectory], [view], tmp_path)


def test_hermes_uses_native_tools_and_skips_parallel_targets():
    record = {
        "id": "h",
        "tools": json.dumps(
            [
                {
                    "type": "function",
                    "function": {"name": "lookup", "parameters": {"type": "object"}},
                }
            ]
        ),
        "conversations": [
            {
                "from": "system",
                "value": "Use tools. You are provided with function signatures within "
                "<tools> </tools> XML tags. Avoid assumptions.\n<tools>[]</tools>",
            },
            {"from": "human", "value": "Look up the number."},
            {"from": "gpt", "value": r"<tool_call>\n{'name':'lookup','arguments':{}}\n</tool_call>"},
        ],
    }
    row = anchors.hermes_trajectory(record)
    assert row["messages"][0]["content"] == "Use tools. Avoid assumptions."
    assert list(sft_rows.assistant_rows(row))[0]["turn"] == "lookup"
    record["conversations"][-1]["value"] *= 2
    assert anchors.hermes_trajectory(record) is None
