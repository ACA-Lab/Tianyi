# OmniGenXL on MLU590

[OmniGenXL](https://huggingface.co/stablediffusionapi/omnigenxl-nsfw-sfw/tree/9261db8950d1d9a14642a1c355ecf4d34b4a479b) is a Stable Diffusion XL checkpoint that turns a text prompt into an image. The launcher downloads the weights from Hugging Face on first use.

## Inference

Run from the repository root. The pipeline loads FP16 weights and follows the VAE’s built-in precision settings for decoding.

```bash
bash tianyi/platforms/MLU_590/omnigenxl_nsfw_sfw/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/omnigenxl_nsfw_sfw/bench.png
```

## GenEval

The [settings](../../../models/omnigenxl_nsfw_sfw/config.json) match the A100 benchmark at 512 × 512 with 50 Euler steps, guidance 7.5 and CPU seeds 42–141. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.85000** on MLU590 and **0.85000** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model omnigenxl_nsfw_sfw
```
