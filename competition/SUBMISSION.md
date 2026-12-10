# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): mistral-small-4-tokenization-cpu16
- Best-use tracks: none
- Team lead: @abdelrahmanmagdii
- Branch of the public fork that holds the final code: opt-mistral

## What changed and why

Text-mode `tokenize_dataset` (`halo/data/preprocessed/tokenization.py`) called the tokenizer once per document,
wrote a placeholder row for an empty document and then ran a second pass over the whole corpus to filter those
rows out. It now maps 256 documents per call (`build_text_batch_processor`, `halo/data/pipeline/text_rows.py`).
A fast tokenizer on transformers' own call encodes each batch in one call to its Rust backend
(`encode_batch_fast`, which tracks no offsets). The ids go to the writer as typed Arrow arrays, `int32`
`input_ids` and `int8` `attention_mask`, the widths the base writes. The map drops an empty or tokenless
document itself, so the filter pass and its second worker pool are gone. The rows, their order and every token
id are the base's.

## Result

Not measured with the kit's full run yet, so the manifest's `result` holds no number.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

The row uses no GPU: 16 map workers on 16 pinned CPUs.

## What it builds on

Nothing.

## Limits

The change covers `--mode text` only: chat and VLM tokenization keep their per-row map and filter pass. A slow
tokenizer, the gigatoken proxy and a tokenizer class that defines its own encode are still called once per
document, and gain only the removed filter pass. On the Rust path transformers no longer logs its one-time
warning for a document longer than `model_max_length`. A text corpus that already holds an `input_ids` column is
baked as `int32` where the base kept that column's own width; the ids are equal.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @abdelrahmanmagdii, 2026-12-06
