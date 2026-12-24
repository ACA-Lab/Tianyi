# Illustrious XL v0.1

[Illustrious XL](https://huggingface.co/OnomaAIResearch/Illustrious-xl-early-release-v0)
is an SDXL checkpoint for anime illustrations. It uses Euler ancestral
sampling with 24 steps, guidance 7.5 and an empty negative prompt at 512 × 512.

## Inference

Run from the repository root. The first run downloads the pinned files from
Hugging Face. Sampling starts from CPU noise and runs on one A100.

```bash
bash tianyi/models/illustrious_xl_v0_1/run.sh --prompt 'a photo of a bench' \
    --seed 42 --output /outputs/illustrious_xl_v0_1/bench.png
```

## Evaluation

[GenEval](../../../evaluation/geneval) uses the first 100 prompts with
seeds 42–141. Both platforms score the generated images on CPU.

```bash
python3 evaluation/geneval/evaluate.py --model illustrious_xl_v0_1
```
