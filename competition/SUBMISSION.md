# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b (trained from its BF16 copy, unsloth/gpt-oss-20b-BF16)
- Best-use tracks: modal, white-circle, baseten, lovable
- Team lead: @abdelrahmanmagdii
- Branch of the public fork that holds the final code: work

## What changed and why

CellAnnotator post-trains gpt-oss-20b with Halo to annotate single-cell clusters: given a human tissue and 15 marker
genes, the model searches a vendored Cell Ontology with two tools, `search_cl` and `get_cl_parents`, and answers with
a CL id. Halo's LoRA SFT trains it on 15,752 rows: tool trajectories whose reasoning notes a teacher model wrote,
plus general chat and tool-call rows. Halo's offline GRPO then runs 108 steps on 483 groups of the SFT model's own
rollouts, rewarded by distance in the ontology and scaled by White Circle policy verdicts. No file of Halo changes:
the work is in `cellannotator/` (data build, training configs and launchers, eval).

## Result

Weighted Cell Ontology accuracy on Frozen-300 (exact id 1.0, one-hop parent 0.5), mean of request seeds 0, 1 and 2:
24.9% for the base model, 41.7% for the fine-tune. Both are served by vLLM 0.32.0 in Halo's vLLM server image with the
same flags and chat template on one H100, greedy, `reasoning_effort` low; the 300 items come from 46 Census
collections no training row uses. Training seed 42.

| Point | Base | Fine-tune |
|---|---|---|
| weighted %, seed 0 | 24.3 | 42.3 |
| weighted %, seed 1 | 24.0 | 41.5 |
| weighted %, seed 2 | 26.3 | 41.3 |
| exact id %, mean of 3 seeds | 21.4 | 38.7 |
| clean panels (150 items), weighted % | 27.1 | 42.6 |
| noisy panels (150 items), weighted % | 22.7 | 40.9 |
| labels seen in training (238 items), weighted % | 27.1 | 50.4 |
| labels unseen in training (62 items), weighted % | 16.4 | 8.3 |
| general capability prompts passed, of 28 | 27 | 28 |

## How to reproduce

The merged BF16 weights are on HuggingFace at
[abdelrahmanmagdii/cellannotator-gpt-oss-20b-halo](https://huggingface.co/abdelrahmanmagdii/cellannotator-gpt-oss-20b-halo),
the data at [abdelrahmanmagdii/cellannotator-halo-data](https://huggingface.co/datasets/abdelrahmanmagdii/cellannotator-halo-data)
and the agents' session files, secrets removed, at
[abdelrahmanmagdii/cellannotator-halo-trajectories](https://huggingface.co/datasets/abdelrahmanmagdii/cellannotator-halo-trajectories).

```bash
python3 cellannotator/eval/score_model.py --model abdelrahmanmagdii/cellannotator-gpt-oss-20b-halo --seeds 0,1,2
```

Run it from the root of the checkout in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, Halo's vLLM server image,
on one GPU; we measured on an H100, where it takes 8 minutes once the weights are in the HF cache. It installs nothing
and needs no token. `--model unsloth/gpt-oss-20b-BF16` scores the base model. Training ran
`cellannotator/train/modal_sft.py --run sftv2`, then `cellannotator/train/modal_grpo.py --run wc`
(recipe `cellannotator/train/gptoss20b_lora_grpo_wc.yaml`), on one B200. With the dataset downloaded,
`CELLANNOTATOR_DATA=<dataset> python3 -m cellannotator.datagen.rebuild_check` rebuilds the eval items, the SFT views
and the GRPO rows offline and checks them byte for byte.

## What it builds on

- CELLxGENE Census 2025-11-08 (Chan Zuckerberg Initiative): marker genes of 237 human datasets.
- Cell Ontology release 2026-11-13, `cl-basic.obo` (CC BY 4.0).
- `unsloth/gpt-oss-20b-BF16`, the BF16 copy of `openai/gpt-oss-20b`.
- `HuggingFaceH4/ultrachat_200k` (MIT) and `NousResearch/hermes-function-calling-v1` (Apache-2.0): rows mixed into SFT.
- NCBI Gene `Homo_sapiens.gene_info`: gene symbols the teacher-note filter checks.

Teacher notes were written by `deepseek-ai/DeepSeek-V4.1-Flash` and judged by `openai/gpt-oss-120b`, both on Baseten.

## Limits

On the 62 items whose label no training row answers, the fine-tune scores 8.3% against the base model's 16.4%: it
learned the labels it was trained on. It stays below a marker-gene kNN on the same reference (44.0%). It makes one
`search_cl` call per item and never backs off to a parent term. Only `reasoning_effort` low was measured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @abdelrahmanmagdii, 2026-12-06
