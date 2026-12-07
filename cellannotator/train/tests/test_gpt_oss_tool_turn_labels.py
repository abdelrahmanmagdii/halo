#!/usr/bin/env python3
"""Halo's last-assistant-turn masking on a gpt-oss tool-call turn, through the real tokenizer and the template the
runs train with: the labels cover the turn's analysis and its call, and nothing before them. Runs where Halo's CPU
tests do (the image, with the openai/gpt-oss-20b tokenizer in the HF cache); skips where that tokenizer is missing."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # the checkout root, for halo and tests.common
from halo.data.completion_spans import mask_batch_to_completion_spans, resolve_span_bounds  # noqa: E402
from tests.common.models import GPT_OSS_20B_OPENAI  # noqa: E402
from tests.common.repo import REPO_ROOT  # noqa: E402
from tests.common.tokenizers import load_cached_tokenizer, resolve_cached_eos_token_ids  # noqa: E402


def test_gpt_oss_last_tool_turn_trains_analysis_and_call_only():
    tokenizer = load_cached_tokenizer(GPT_OSS_20B_OPENAI)
    tokenizer.chat_template = (REPO_ROOT / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja").read_text(encoding="utf-8")
    eos = resolve_cached_eos_token_ids(GPT_OSS_20B_OPENAI, tokenizer)
    call = {"type": "function", "function": {"name": "search", "arguments": '{"query": "cell"}'}}
    history = [
        {"role": "user", "content": "Markers"},
        {"role": "assistant", "content": "First analysis", "tool_calls": [call]},
        {"role": "tool", "content": "Candidates"},
    ]
    turn = {"role": "assistant", "content": "Refine search", "tool_calls": [call]}
    prefix = tokenizer.apply_chat_template(history, tokenize=False)
    text = tokenizer.apply_chat_template([*history, turn], tokenize=False)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    start = len(tokenizer(prefix, add_special_tokens=False)["input_ids"])

    marker = "<|start|>assistant"
    input_ids = torch.tensor([ids])
    batch = mask_batch_to_completion_spans(
        {"input_ids": input_ids, "labels": input_ids.clone()},
        tokenizer(marker, add_special_tokens=False)["input_ids"],
        eos,
        train_on_last_assistant_only=True,
        response_prompt_template=marker,
        tokenizer=tokenizer,
        span_bounds=resolve_span_bounds(tokenizer, marker, eos),
    )
    labels = batch["labels"][0].tolist()
    assert labels == [-100] * start + ids[start:]
    assert "Refine search" in text[len(prefix) :]
    assert text.endswith("<|call|>")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
