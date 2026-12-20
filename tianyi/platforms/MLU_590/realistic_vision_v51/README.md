# Realistic Vision v5.1 on MLU590

[Realistic Vision v5.1](https://huggingface.co/stablediffusionapi/realistic-vision-v51/tree/19e3643d7d963c156d01537188ec08f0b79a514a) is a Stable Diffusion model for photographic images. Both platforms use the safetensors release published by stablediffusionapi on Hugging Face.

## Inference

One MLU590 generates a 512 × 512 image in FP16. The [A100 and MLU settings](../../../models/realistic_vision_v51/config.json) use PNDM with 50 steps, guidance 7.5 and a seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/realistic_vision_v51/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/realistic_vision_v51/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.82500** on MLU590 and **0.80000** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model realistic_vision_v51
```
