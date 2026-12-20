# Fluently XL v4 on MLU590

[Fluently XL v4](https://huggingface.co/fluently/Fluently-XL-v4/tree/aa3c0e2b0eee17d7f2dcfeac0098e63d7cc79403) is an SDXL checkpoint for text-to-image generation. Weights come from Hugging Face on first use.

## Inference

Run from the repository root. The launcher downloads the FP16 variants of the two text encoders, U-Net and VAE.

```bash
bash tianyi/platforms/MLU_590/fluently_xl_v4/run.sh \
    --prompt 'a red bicycle by a brick wall' --seed 42 --output /outputs/fluently_xl_v4/sample.png
```

## GenEval

The [settings](../../../models/fluently_xl_v4/config.json) match the A100 benchmark at 512 × 512 with 50 Euler ancestral steps, guidance 7.5 and seeds 42–141.

GenEval generates one image per prompt on MLU590 and scores all 100 images on CPU in the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.82500** on MLU590 and **0.82500** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model fluently_xl_v4
```
