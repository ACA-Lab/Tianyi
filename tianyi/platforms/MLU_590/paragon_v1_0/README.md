# Paragon V1.0 on MLU590

[Paragon V1.0](https://huggingface.co/SG161222/Paragon_V1.0/tree/a14527663e4c65e4af9095008a9973db1b23d2f5) is a Stable Diffusion text-to-image model. The launcher downloads the checkpoint from Hugging Face and loads the text encoder, UNet and bundled VAE in FP16.

## Inference

Generate a 512 × 512 image with 30 Euler ancestral steps, guidance 7 and CLIP skip 2.

```bash
bash tianyi/platforms/MLU_590/paragon_v1_0/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/paragon_v1_0/bench.png
```

## GenEval

The evaluator uses the first 100 prompts and seeds 42–141. Images are generated on MLU590 and scored on CPU in the same Docker image. The [GenEval](../../../../evaluation/geneval/README.md) score was **0.74375** on MLU590 and **0.76875** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model paragon_v1_0
```
