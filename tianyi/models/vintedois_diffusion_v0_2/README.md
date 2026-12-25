# Vintedois Diffusion v0.2

[Vintedois](https://huggingface.co/22h/vintedois-diffusion-v0-2) is a Stable Diffusion model for short text prompts.
It generates 512 × 512 images with the author's Euler ancestral sampler, 30 steps and guidance 7.5.
The launcher downloads the [pinned weights](config.json) from Hugging Face.

## Inference

Run from the repository root to generate one image.

```bash
bash tianyi/models/vintedois_diffusion_v0_2/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/vintedois_diffusion_v0_2/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate.py --model vintedois_diffusion_v0_2 --full
```

This evaluates all 553 [GenEval](../../../evaluation/geneval/README.md) prompts in release order.
The A100 scored **0.36327** across six categories. Images and scores are saved under `outputs/vintedois_diffusion_v0_2/geneval553/`.
