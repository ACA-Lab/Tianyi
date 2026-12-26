# Anything v5 on MLU590

[Anything v5](https://huggingface.co/stablediffusionapi/anything-v5/tree/095f2abb647d239d7988e34ea236d20153f11573) is a Stable Diffusion model for anime illustrations. Both platforms load the same Diffusers safetensors from Hugging Face and share the inference code.

## Inference

One MLU590 generates a 512 × 512 image with an FP16 text encoder and UNet and an FP32 VAE decoder. The [A100 and MLU settings](../../../models/anything_v5/config.json) use PNDM with 50 steps, guidance 7.5 and a seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/anything_v5/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/anything_v5/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.74375** on MLU590 and **0.75000** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model anything_v5
```
