# Realistic Vision v4.0 on MLU590

[Realistic Vision v4.0](https://huggingface.co/SG161222/Realistic_Vision_V4.0_noVAE/tree/1685907c0283c7278ba26c5fe561506f564b48d3) generates photographic images from text. The pinned Diffusers release includes VAE weights despite the current repository name ending in `_noVAE`.

## Inference

One MLU590 generates a 512 × 512 image with an FP16 text encoder and UNet and an FP32 VAE decoder. The [A100 and MLU settings](../../../models/realistic_vision_v4_0/config.json) use multistep DEIS with 50 steps, guidance 7.5 and a seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/realistic_vision_v4_0/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/realistic_vision_v4_0/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.85000** on MLU590 and **0.85000** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model realistic_vision_v4_0
```
