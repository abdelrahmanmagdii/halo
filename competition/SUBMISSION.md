# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): mistral-small-4-tokenization-cpu16
- Best-use tracks: modal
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

A profile of the base at 16 workers showed where its clock goes: of 29.65 s, loading the tokenizer and the sample
took 2.85 s, the map 19.94 s and the filter pass 6.86 s. That profile ran in a CPU-only Modal container with
slower CPUs than the measured one. On one worker's shard of 6250 documents the per-document call took 13.42 s,
transformers' batched call 12.98 s and `encode_batch_fast` 11.10 s, both at 256 documents. One process with 16
Rayon threads took 25.81 s over the whole sample against 15.19 s for 16 forked workers, so the change keeps the
workers.

## Result

Text-tokens per second over the whole pinned text sample, on 16 pinned CPUs: 7242221.1 on the base and
11535210.0 with the change, a gain of 1.5928 (+59.28%). The kit's noise margin for the point is 0.202. Conditions:
reference row `mistral-small-4-tokenization-cpu16`, a cold run of the whole sample per launch, 3 interleaved
repeats per side after one discarded warm-up launch per side, base `f46dfdbb`, measured at commit `712a9adb` by
`compare.py run`. The row trains nothing and has no seed. The checks `inputs`, `batch_digests`, `cold_launches`
and `whole_launch` passed on every repeat: all 8 launches wrote 100000 rows and 104641091 tokens with one
`content_sha256`.

- whole sample: 7242221.1 on the base, 11535210.0 with the change

| Launch | Base, text-tokens/s | Head, text-tokens/s |
|---|---|---|
| warm-up, discarded | 7164152.7 | 12158329.3 |
| 1 | 6745655.3 | 11535210.0 |
| 2 | 7242221.1 | 10710933.6 |
| 3 | 7260418.6 | 11907193.4 |
| median | 7242221.1 | 11535210.0 |

From launch to exit the median launch took 28.6 s on the base and 23.1 s with the change.

The same code on six other rows, each run by `compare.py run` at commit `86cf90fc` in its own CPU-only Modal
container with 18 CPU cores and 24 GiB. These rates are not comparable with the B200 result above or across rows.
The four checks passed on every repeat of each row. The two Muse tokenization rows were not run.

| Row | Base | Head | Gain | Noise margin |
|---|---|---|---|---|
| `gpt-oss-20b-tokenization-cpu16`, text-tokens/s | 3533331.8 | 5797644.5 | 1.6408 | 0.094 |
| `gemma4-26b-a4b-tokenization-cpu16`, text-tokens/s | 2658400.9 | 3596515.4 | 1.3529 | 0.180 |
| `nemotron-3.5-lightning-tokenization-cpu16`, text-tokens/s | 3643865.2 | 6381152.8 | 1.7512 | 0.193 |
| `inkling2-small-tokenization-cpu16`, text-tokens/s | 3491590.0 | 6034190.1 | 1.7282 | 0.095 |
| `qwen3-4b-tokenization-cpu16`, text-tokens/s | 3084086.7 | 4812948.6 | 1.5606 | 0.040 |
| `mistral-small-4-data-processing-cpu16`, rows/s | 3540.4 | 5762.0 | 1.6275 | 0.072 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

The row uses no GPU: 16 map workers on 16 pinned CPUs. It was measured on Modal, in one container with one B200,
18 CPU cores and 48 GiB on `public.ecr.aws/whitecircle/halo:blackwell-1.3.1`. The whole `compare.py run` took 5
minutes there (278 s for 8 launches), and one launch 22.4 to 29.2 s. The kit's `result.json`, its report, the
container's log and the two profile files are in `competition/artifacts/opt-mistral/`, and the six other rows'
results in its `cross-check/` folder.

## What it builds on

Nothing.

## Limits

The change covers `--mode text` only: chat and VLM tokenization keep their per-row map and filter pass. A slow
tokenizer, the gigatoken proxy and a tokenizer class that defines its own encode are still called once per
document, and gain only the removed filter pass. On the Rust path transformers no longer logs its one-time
warning for a document longer than `model_max_length`. A text corpus that already holds an `input_ids` column is
baked as `int32` where the base kept that column's own width; the ids are equal.

The kit records no GPU name for this CPU-only row, so the B200 appears only in the container's log. Modal's
sandbox gives no cgroup CPU reading, and its hosts are shared, not the idle node the guide asks for. The gain
depends on the host's CPUs: the fixed parts of a launch, loading and starting the workers, weigh more on faster
ones.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @abdelrahmanmagdii, 2026-12-06
