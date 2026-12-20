# Explicit Freedom WAI on MLU590

[Explicit Freedom WAI](https://huggingface.co/stablediffusionapi/explicit-freedom-nsfw-wai/tree/caa0219ccc9dcbbcb63bc93539be28b6453a1ec6) is an SDXL text-to-image checkpoint distributed by Stable Diffusion API. The launcher downloads the weights from Hugging Face on first use.

## Inference

Run from the repository root. The pipeline loads FP16 weights and follows the VAE’s built-in precision settings for decoding.

```bash
bash tianyi/platforms/MLU_590/explicit_freedom_wai/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/explicit_freedom_wai/bench.png
```

## GenEval

The [settings](../../../models/explicit_freedom_wai/config.json) match the A100 benchmark at 512 × 512 with 50 Euler steps, guidance 7.5 and CPU seeds 42–141. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.83750** on MLU590 and **0.81875** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model explicit_freedom_wai
```
