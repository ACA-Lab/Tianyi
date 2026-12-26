# seek.art MEGA on MLU590

[seek.art MEGA](https://huggingface.co/coreco/seek.art_MEGA/tree/99f2cc89b15c566d941c627938894d932ee45150) is a Stable Diffusion checkpoint for text-to-image generation. The launcher downloads the Diffusers components directly from Hugging Face.

## Inference

One MLU590 generates a 512 × 512 image in FP16. The [A100 and MLU settings](../../../models/seek_art_mega/config.json) use DDIM with 50 steps, guidance 7.5 and a seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/seek_art_mega/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/seek_art_mega/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.76875** on MLU590 and **0.74375** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model seek_art_mega
```
