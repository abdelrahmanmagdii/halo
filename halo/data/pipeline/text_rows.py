"""Text row processors: the chat render and tokenization a coordinated map runs over a text corpus, a row at a time
for conversations and a batch at a time for raw-text documents."""

import functools
from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
from datasets import Features, List, Value
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
    warn_if_reply_misses_generation_prompt,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.data.token_alignment import ALIGNED_ROW_COLUMNS, tokenize_aligned_training_conversation
from halo.models.introspection.context_window import is_bounded_length

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)

# A raw-text map's columns, at the widths ``datasets`` gives these two names when it infers them.
TEXT_DOCUMENT_FEATURES = Features({"input_ids": List(Value("int32")), "attention_mask": List(Value("int8"))})
_INPUT_IDS_TYPE, _ATTENTION_MASK_TYPE = TEXT_DOCUMENT_FEATURES.arrow_schema.types

# Documents a raw-text map encodes per call: a batch holds every document's encoding at once, and the backend's batch
# call slows as that grows.
TEXT_DOCUMENT_BATCH_ROWS = 256


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    encoded, _ = tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )
    return encoded


def tokenize_aligned_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    teacher_tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
) -> dict[str, list[int] | np.ndarray]:
    """:func:`tokenize_training_row` plus the teacher's tokens of the same text and the groups aligning the two
    (:func:`~halo.data.token_alignment.tokenize_aligned_training_conversation`), as int32 arrays: ``datasets`` stores
    ``input_ids`` as int32 by its name alone and would store these as int64."""
    tokenized = tokenize_aligned_training_conversation(
        tokenizer,
        teacher_tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )
    return tokenized | {name: np.asarray(tokenized[name], dtype=np.int32) for name in ALIGNED_ROW_COLUMNS}


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
    teacher_tokenizer: PreTrainedTokenizer | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed. A
    ``teacher_tokenizer`` adds the teacher's tokens of each training row and their alignment
    (:func:`tokenize_aligned_training_row`), the row dropped when either side is over ``max_length``."""
    if not add_generation_prompt:
        warn_if_reply_misses_generation_prompt(tokenizer)
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    if teacher_tokenizer is not None:
        none_example.update({name: np.zeros(1, dtype=np.int32) for name in ALIGNED_ROW_COLUMNS})
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    if teacher_tokenizer is None:
        tokenize_row = functools.partial(
            tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs
        )
    else:
        tokenize_row = functools.partial(
            tokenize_aligned_training_row,
            tokenizer=tokenizer,
            teacher_tokenizer=teacher_tokenizer,
            eos_token_ids=eos_token_ids,
            **knobs,
        )

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if max(len(tokenized["input_ids"]), len(tokenized.get("teacher_input_ids", ()))) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def _uses_stock_fast_call(tokenizer: PreTrainedTokenizer) -> bool:
    """Whether calling ``tokenizer`` is transformers' own fast-tokenizer call, which its Rust backend can stand in
    for. A slow tokenizer, the gigatoken proxy and a class that defines its own call or encode are not."""
    return all(
        getattr(type(tokenizer), name, None) is getattr(PreTrainedTokenizerFast, name)
        for name in ("__call__", "_encode_plus")
    )


def _encode_documents(tokenizer: PreTrainedTokenizer, texts: list[str]) -> list[list[int]]:
    """Each text's ids as ``tokenizer(text, add_special_tokens=False, truncation=False)`` returns them. transformers'
    own fast tokenizer encodes the batch in one backend call that tracks no offsets; any other encodes text by text."""
    if not _uses_stock_fast_call(tokenizer):
        return [tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in texts]
    backend = tokenizer.backend_tokenizer
    # The state the stock call sets before it encodes: a backend another call left truncating or padding would cut or
    # pad these rows.
    backend.no_truncation()
    backend.no_padding()
    backend.encode_special_tokens = tokenizer.split_special_tokens
    return [encoding.ids for encoding in backend.encode_batch_fast(texts, add_special_tokens=False)]


def build_text_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
) -> Callable[[dict[str, list]], pa.Table]:
    """Batched map for raw-text (pretraining) documents, typed as :data:`TEXT_DOCUMENT_FEATURES`: a trailing EOS per
    document so packing keeps boundaries. ``truncate=False`` when packing leaves the overflow to the strategy
    (``bfd_split`` keeps it, ``bfd`` drops it). A document that is empty, not text or left without a token is dropped
    here: the map returns the rows to keep, fewer than it read, and no rejection row."""
    eos_id = tokenizer.eos_token_id
    add_eos = append_eos and eos_id is not None
    # Reserve the last slot for EOS before appending, so an at/over-max_length doc keeps its EOS.
    cap = max_length - 1 if add_eos else max_length

    def process_batch(batch: dict[str, list]) -> pa.Table:
        texts = [text for text in batch.get(text_field, ()) if isinstance(text, str) and text]
        rows = []
        for ids in _encode_documents(tokenizer, texts):
            if truncate and len(ids) > cap:
                ids = ids[:cap]
            if add_eos:
                ids = ids + [eos_id]
            if len(ids):
                rows.append(ids)
        input_ids = pa.array(rows, type=_INPUT_IDS_TYPE)
        ones = pa.repeat(pa.scalar(1, type=_ATTENTION_MASK_TYPE.value_type), len(input_ids.values))
        attention_mask = pa.ListArray.from_arrays(input_ids.offsets, ones)
        return pa.table({"input_ids": input_ids, "attention_mask": attention_mask})

    return process_batch
