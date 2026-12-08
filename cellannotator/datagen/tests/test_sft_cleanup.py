import json

import pytest
from cellannotator.datagen import sft_rows, sft_v2
from cellannotator.datagen import teacher_justifications as teacher


def item(iid):
    return {
        "item_id": iid,
        "cl_id": "CL:0000765",
        "cl_name": "erythroblast",
        "tissue": "liver",
        "genes": ["ALAS2", "HBG2"],
        "condition": "clean",
    }


def stage1_row(view, first_query):
    messages = teacher.stage1_messages(view)
    teacher.execute(
        messages, view["item_id"], 1, "search_cl", {"query": first_query}, "The `ALAS2` profile supports a cell."
    )
    if first_query == "hepatocyte":
        teacher.execute(
            messages, view["item_id"], 2, "search_cl", {"query": "erythroblast"}, "Try an erythroid search."
        )
    return teacher.finish_v2(view, messages, view["cl_id"], view["cl_name"])


def test_caches_keep_original_queries_and_reject_rule_breaking_drafts(tmp_path, monkeypatch):
    monkeypatch.setattr(sft_v2, "OUTPUT", tmp_path)
    folder = tmp_path / "full"
    folder.mkdir()
    views = [item(iid) for iid in ("miss", "hit", "good", "swapped", "backticks", "omit")]
    old = [stage1_row(views[0], "hepatocyte"), stage1_row(views[1], "erythroblast")]
    (folder / "trajectories.jsonl").write_text("".join(json.dumps(row) + "\n" for row in old))
    drafts = [
        ("good", "The `ALAS2` profile supports erythroblasts.", "erythroblast"),
        ("swapped", "The `ALAS2` profile supports hepatocytes.", "hepatocyte"),
        ("backticks", "The `ALAS2` profile supports an `erythroblast`.", "erythroblast"),
        ("omit", "An erythroid hypothesis fits `ALAS2`.", "erythroblast"),
    ]
    (folder / "teacher_cache.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "item_id": iid,
                    "response": {
                        "finish_reason": "stop",
                        "content": json.dumps(
                            {
                                "sentences": [note, "The evidence is limited."],
                                "query": query,
                            }
                        ),
                    },
                }
            )
            + "\n"
            for iid, note, query in drafts
        )
    )
    excluded = {}
    accepted, _, recovered, _ = sft_v2.cached_baselines(views, exclusions=excluded)
    assert recovered == 1 and set(accepted) == {"hit", "good"}
    assert accepted["hit"]["stage1_note"] == {"source": "trajectory", "query": "erythroblast"}
    assert accepted["good"]["stage1_note"] == {"source": "draft", "query": "erythroblast"}
    assert excluded == {
        "miss": "trajectory_query_swapped",
        "swapped": "draft_query_swapped",
        "backticks": "draft_invalid_backticks",
        "omit": "draft_omits_query",
    }
    with pytest.raises(ValueError, match="swapped"):
        sft_v2.assert_stage1_query(accepted["good"], "hepatocyte")


def parent_fixture(second="The markers cannot distinguish the retinal subtypes."):
    messages = [
        {"role": "system", "content": "System"},
        {"role": "user", "content": "User"},
        {
            "role": "assistant",
            "content": "An archival first note should stay outside training.",
            "tool_calls": [
                {"id": "first", "function": {"name": "search_cl", "arguments": '{"query":"example"}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "first", "content": '["é"]'},
        {
            "role": "assistant",
            "content": second,
            "tool_calls": [
                {"id": "second", "function": {"name": "get_cl_parents", "arguments": '{"cl_id":"CL:0000000"}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "second", "content": "[]"},
        {"role": "assistant", "content": '{"cell_type":"cell","cl_id":"CL:0000000"}', "thinking": ""},
    ]
    trajectory = {"item_id": "fixture", "source": "cellannotator", "messages": messages, "tools": teacher.TOOL_SPECS}
    call = {key: val for key, val in messages[2].items() if key != "content"}
    result = {**messages[3], "content": json.dumps(json.loads(messages[3]["content"]))}
    return trajectory, call, result


def test_parent_context_is_verbatim_and_only_turns_two_and_three_train():
    original, call, result = parent_fixture()
    row = sft_v2.freeze_parent_context(original, call, result)
    assert row["trained_assistant_turns"] == [2, 3]
    assert row["parent_first_note"] == original["messages"][2]["content"]
    assert row["messages"][2:4] == [call, result]
    rows = list(sft_rows.assistant_rows(row))
    assert [entry["turn"] for entry in rows] == ["get_cl_parents", "answer"]
    sft_v2.assert_parent_training_rows(rows, {"fixture": row})
    rows[0]["messages"][-1] = {**rows[0]["messages"][-1], "content": row["parent_first_note"]}
    with pytest.raises(ValueError, match="archived parent first note"):
        sft_v2.assert_parent_training_rows(rows, {"fixture": row})


@pytest.mark.parametrize("phrase", ["Earlier", "Previously", "As noted", "Initially", "My hypothesis"])
def test_parent_second_note_must_stand_alone(phrase):
    original, call, result = parent_fixture(f"{phrase}, the evidence was ambiguous.")
    with pytest.raises(ValueError, match="earlier note"):
        sft_v2.freeze_parent_context(original, call, result)


def test_paid_preflight_uses_ledger_and_refuses_more_than_300(tmp_path):
    ledger = tmp_path / "ledger"
    tasks = [(item(iid), "single", {"query": "erythroblast"}) for iid in ("cached", "fresh")]
    ledger.write_text(
        json.dumps({"item_id": f"cached:{teacher.V2_TEACHER_REVISION}:single:first:0", "response": {"content": "{}"}})
        + "\n"
    )
    assert sft_v2.cleanup_paid_views(tasks, ledger) == ["fresh"]
    sft_v2.assert_cleanup_call_budget(["x"] * 300)
    with pytest.raises(ValueError, match="301 views"):
        sft_v2.assert_cleanup_call_budget(["x"] * 301)
