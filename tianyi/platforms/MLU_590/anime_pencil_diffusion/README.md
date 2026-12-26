# Anime Pencil Diffusion on MLU590

Anime Pencil Diffusion generates pencil-style illustrations at 512 × 512.
The MLU runs the text encoder, UNet and VAE in FP16. The
[A100 settings](../../../models/anime_pencil_diffusion/config.json) specify
20 DDIM steps and guidance 7.5. The CPU uses Philox to approximate
the initial CUDA noise for each seed.

## Inference

Run from the repository root. The first run downloads the
[weights](https://huggingface.co/yehiaserag/anime-pencil-diffusion/tree/3f9b86b54e092a86012df06e172f9f152c2b7edf) from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/anime_pencil_diffusion/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/anime_pencil_diffusion/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model anime_pencil_diffusion
```

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images with seeds 42–141.
The CPU evaluator averages the single-object and two-object accuracies.
MLU590 scored **0.64375** and A100 scored **0.65**.
