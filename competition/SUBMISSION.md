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
genes, the model searches a vendored Cell Ontology with two tools and answers with a CL id. `search_cl` returns the
ontology's name matches, then the five cell types whose marker panels in a frozen training-split reference overlap the
genes most; `get_cl_parents` walks up the ontology. Halo's LoRA SFT trains on 19,101 rows (tool turns on that search
answered with the gold label, plus general chat and tool-call rows). Halo's offline GRPO then trains on 524 groups of
the SFT model's own rollouts, rewarded by distance in the ontology and scaled by White Circle policy verdicts; the
submitted model is its step-54 save. No file of Halo changes: the work is in `cellannotator/`.

## Result

Weighted Cell Ontology accuracy on Frozen-300 (exact id 1.0, one-hop parent 0.5), mean of request seeds 0, 1 and 2:
**29.56% for the base model, 46.16% for the fine-tune** (42.88% exact ids). Both are served by vLLM 0.32.0 in Halo's
vLLM server image on one H100 with the same flags, chat template and tools, temperature 0, `reasoning_effort` low; the
300 items come from 46 Census collections no training row uses. Paired over items, the gap is +16.61 points (95%
collection-bootstrap CI [+11.16, +22.16]). Every number is rounded against the fine-tune.

| Point | Baseline | Fine-tune |
|---|---|---|
| weighted %, seeds 0 / 1 / 2 (base model) | 29.0 / 29.84 / 29.84 | 45.66 / 46.83 / 46.0 |
| exact id %, mean of 3 seeds (base model) | 26.0 | 42.88 |
| clean / noisy panels (150 items each), weighted % (base model) | 30.12 / 29.0 | 48.33 / 44.0 |
| labels seen / unseen in training (238 / 62 items), weighted % (base model) | 33.06 / 16.13 | 55.53 / 10.21 |
| **marker-overlap kNN, no model, weighted %**: +2.16 [-2.24, +6.89], includes 0 | 44.0 | 46.16 |
| **marker-overlap kNN, no model, exact id %**: +5.22 [+0.68, +10.06] | 37.67 | 42.88 |
| items flagged by 3 White Circle grounding policies in any turn, seed 0, % (base model; 104 vs 3 items, p = 2.05e-29) | 34.66 | 1.0 |
| generated tokens / tool calls per item, mean of 3 seeds (base model; lower is better) | 223.37 / 1.14 | 127.91 / 1.0 |
| GSM8K-100 / MMLU college_biology-100, effort low, % (base model) | 93.0 / 90.0 | 95.0 / 92.0 |

## How to reproduce

Weights: [abdelrahmanmagdii/cellannotator-gpt-oss-20b-halo](https://huggingface.co/abdelrahmanmagdii/cellannotator-gpt-oss-20b-halo);
data: [abdelrahmanmagdii/cellannotator-halo-data](https://huggingface.co/datasets/abdelrahmanmagdii/cellannotator-halo-data);
agent sessions, secrets removed: [abdelrahmanmagdii/cellannotator-halo-trajectories](https://huggingface.co/datasets/abdelrahmanmagdii/cellannotator-halo-trajectories).

```bash
python3 cellannotator/eval/score_model.py --model abdelrahmanmagdii/cellannotator-gpt-oss-20b-halo --seeds 0,1,2
```

Run it from the checkout's root in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` on one GPU; it installs nothing
and needs no token, and `--model unsloth/gpt-oss-20b-BF16` scores the base model. On an H100 it took 9 minutes from a
cold start (528.5 s, the 42 GB download included) and scored 46.16, 45.33 and 46.33 (mean 45.94): vLLM's batched
decoding at temperature 0 is not bit-for-bit repeatable. Training ran
`cellannotator/train/modal_sft.py --run sftv4`, then `cellannotator/train/modal_grpo.py --run wc_v4` (recipe
`cellannotator/train/gptoss20b_lora_grpo_wc_v4.yaml`, max_steps 108, submitted checkpoint-54) on one B200, training
seed 42. With the dataset downloaded, `CELLANNOTATOR_DATA=<dataset> python3 -m cellannotator.datagen.rebuild_check`
rebuilds the eval items, SFT views, SFT v4 rows and both GRPO row sets offline and checks them byte for byte.
The run logs, per-seed results and training logs are in `cellannotator/eval/results/`.

## What it builds on

CELLxGENE Census 2025-11-08 (237 human datasets); Cell Ontology release 2026-11-13 (CC BY 4.0);
`unsloth/gpt-oss-20b-BF16`; `HuggingFaceH4/ultrachat_200k` (MIT) and `NousResearch/hermes-function-calling-v1`
(Apache-2.0); NCBI Gene `Homo_sapiens.gene_info`. Teacher notes by `deepseek-ai/DeepSeek-V4.1-Flash`, judged by
`openai/gpt-oss-120b`, both on Baseten.

## Limits

On the 62 items whose label no training row answers, the fine-tune scores 10.21% weighted against the base model's
16.13%: it learned the labels it was trained on. Its weighted lead over the marker-overlap kNN is within noise (the CI
spans 0); only its exact-id lead excludes 0. It makes one `search_cl` call per item and never backs off to a parent
term. White Circle scored every turn of seed 0, reasoning included: 95 of the base model's 104 flagged items were flagged only in
reasoning written before its search, and the base model's final id came from a tool in 297 of its 298 valid answers.
Of the fine-tune's 3 flags, 2 are real and 1 is a false positive. Frozen-300 was measured only at
`reasoning_effort` low. On a 28-prompt general suite it passes 25, against the base model's 27 in a Dec 7 run:
its 3 code answers are correct but start with a stray `code` token, which the base model also emits on 1 of 3.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @abdelrahmanmagdii, 2026-12-06
