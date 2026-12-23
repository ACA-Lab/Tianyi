# MagicalMix v2

MagicalMix v2 is a Stable Diffusion 1.5 checkpoint for anime-style illustrations. The Softer preset uses Euler ancestral at 40 steps, CFG 8 and CLIP skip 2. The shared configuration starts at 512 × 768 and uses 2× latent upsampling before the 30-step second pass at 0.5 denoising strength. [Model card](https://huggingface.co/mekabu/MagicalMix_v2/tree/8154b4bf3b9798bed2d71c50645222a6b0a526f0) · [Configuration](config.json)

## Inference

The first run downloads the checkpoint, VAE and negative embeddings from Hugging Face.

```sh
bash tianyi/models/magical_mix_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/magical_mix_v2/bench.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts with seeds 42–141.

```sh
python3 evaluation/geneval/evaluate.py --model magical_mix_v2
```
