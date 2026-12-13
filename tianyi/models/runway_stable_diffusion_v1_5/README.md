# Runway Stable Diffusion v1.5

Stable Diffusion v1.5 generates 512 × 512 images from text. The first run
downloads the text encoder, U-Net and VAE from the same
[Diffusers snapshot](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14).
All three run in FP16 on one A100.

## Inference

The [default settings](config.json) use 50 PNDM steps, guidance 7.5 and
an empty negative prompt. The CPU draws the initial noise from the seed.

```bash
bash tianyi/models/runway_stable_diffusion_v1_5/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses seeds 42–141 for
the first 100 prompts. It reports the mean of the single-object and
two-object accuracies.

```bash
python3 evaluation/geneval/evaluate.py --model runway_stable_diffusion_v1_5
```
