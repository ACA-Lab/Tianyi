# Juggernaut XL Lightning on MLU590

[Juggernaut XL Lightning](https://huggingface.co/RunDiffusion/Juggernaut-XL-Lightning/tree/9c35e7ca1112b7e567ae7b24400b83935909916d) is a distilled SDXL checkpoint for text-to-image generation. The launcher downloads the weights from Hugging Face on first use.

## Inference

Run from the repository root. The pipeline loads FP16 weights and follows the VAE’s built-in precision settings for decoding.

```bash
bash tianyi/platforms/MLU_590/juggernaut_xl_lightning/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/juggernaut_xl_lightning/bench.png
```

## GenEval

The [settings](../../../models/juggernaut_xl_lightning/config.json) match the A100 benchmark at 512 × 512 with 50 Euler steps, guidance 7.5 and CPU seeds 42–141. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.82500** on MLU590 and **0.80625** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model juggernaut_xl_lightning
```
