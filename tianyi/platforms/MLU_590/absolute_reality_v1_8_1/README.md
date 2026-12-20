# AbsoluteReality v1.8.1 on MLU590

[AbsoluteReality v1.8.1](https://huggingface.co/digiplay/AbsoluteReality_v1.8.1/tree/c8b43b47c1183704fce43d512d496304dc9c23df) is a Stable Diffusion checkpoint for photographic images. The launcher downloads the pinned Diffusers release from Hugging Face.

## Inference

One MLU590 generates a 512 × 512 image in FP16. The [A100 and MLU settings](../../../models/absolute_reality_v1_8_1/config.json) use DDIM with 50 steps, guidance 7.5 and a seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/absolute_reality_v1_8_1/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/absolute_reality_v1_8_1/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.87500** on MLU590 and **0.85000** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model absolute_reality_v1_8_1
```
