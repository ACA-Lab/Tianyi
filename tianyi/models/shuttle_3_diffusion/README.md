# Shuttle 3 Diffusion on A100

[Shuttle 3](https://huggingface.co/shuttleai/shuttle-3-diffusion/tree/7b614c4766aa486b7a1af9234cfce94255b1623b)
is a FLUX text-to-image model. The author's four-step example generates
1024 × 1024 images with guidance 3.5 and a 256-token T5 limit.

## Inference

The first run downloads the [pinned checkpoint](config.json). One A100 runs
the text encoders, transformer and VAE in BF16.

```bash
bash tianyi/models/shuttle_3_diffusion/run.sh --prompt 'a weathered wooden bench in a snowy park' \
    --seed 42 --output /outputs/shuttle_3.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate.py --model shuttle_3_diffusion
```

[GenEval](../../../evaluation/geneval) uses the first 100 prompts with CPU
seeds 42–141. For the paired comparison, add `--generate-only` and score
both batches with the same detector. On the MLU_590 branch, run
`python3 evaluation/geneval/evaluate_MLU590.py --model shuttle_3_diffusion --score-only outputs/shuttle_3_diffusion/geneval100`
for the A100 batch.
