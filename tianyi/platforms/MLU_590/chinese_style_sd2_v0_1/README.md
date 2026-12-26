# Midu Chinese Style SD2 v0.1 on MLU590

[Midu Chinese Style SD2 v0.1](https://huggingface.co/Midu/chinese-style-stable-diffusion-2-v0.1/tree/e72171a8be05efab9a0de8e48d06cc569cd37217) is a Stable Diffusion 2 checkpoint for Chinese-style illustrations. Weights come from Hugging Face on first use.

## Inference

Run from the repository root. The tokenizer uses Midu’s WordPiece vocabulary and CLIP boundary tokens. The text encoder and U-Net run in FP16, and the VAE decodes in FP32.

```bash
bash tianyi/platforms/MLU_590/chinese_style_sd2_v0_1/run.sh \
    --prompt 'an ink painting of mountains' --seed 42 --output /outputs/chinese_style_sd2_v0_1/sample.png
```

## GenEval

The [settings](../../../models/chinese_style_sd2_v0_1/config.json) match the A100 benchmark at 512 × 512 with 50 Euler steps, guidance 7.5 and seeds 42–141. The MLU runner uses eager attention to preserve the U-Net’s attention precision.

GenEval generates one image per prompt on MLU590 and scores all 100 images on CPU in the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.28750** on MLU590 and **0.28750** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model chinese_style_sd2_v0_1
```
