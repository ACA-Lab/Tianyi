# Ligne Claire Anime Diffusion on MLU590

[Ligne Claire Anime Diffusion](https://huggingface.co/breakcore2/ligne_claire_anime_diffusion/tree/0e89c2e14030f1afdc77b208e35aaf4a597238d9) is a Stable Diffusion 1.5 checkpoint for anime illustrations with clear outlines and flat colors. The launcher downloads the pinned checkpoint, model configuration and CLIP files from Hugging Face. It shares the A100 configuration for FP16, 512 × 512 output, 50 DDIM steps, guidance 7.5 and CPU-seeded noise.

## Inference

```sh
bash tianyi/platforms/MLU_590/ligne_claire_anime_diffusion/run.sh --prompt 'a girl riding a bicycle past a flower shop' --seed 42 --output /outputs/bicycle.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model ligne_claire_anime_diffusion
```

The 100-prompt GenEval scores were 0.68750 on MLU590 and 0.69375 on A100. GenEval scores the generated images with the shared CPU detector.
