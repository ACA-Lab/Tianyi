# Portrait+ on MLU590

[Portrait+](https://huggingface.co/wavymulder/portraitplus/tree/edc3dc5233916dd716d1413dc2f8d427cb4f3e69) is a Stable Diffusion checkpoint for portrait photography. The launcher uses the Diffusers safetensors from Hugging Face.

## Inference

One MLU590 generates a 512 × 512 image with an FP16 text encoder and UNet and an FP32 VAE decoder. The [A100 and MLU settings](../../../models/portrait_plus/config.json) use PNDM with 50 steps, guidance 7.5 and a seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/portrait_plus/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/portrait_plus/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.53125** on MLU590 and **0.55000** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model portrait_plus
```
