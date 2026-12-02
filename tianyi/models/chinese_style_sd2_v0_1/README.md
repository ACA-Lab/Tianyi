# Midu Chinese Style Stable Diffusion 2 v0.1

The archived A100 evaluation used Midu's WordPiece vocabulary with CLIP boundary IDs 49406 and 49407. It ran the UNet and text encoder in FP16 with FP32 VAE decoding, 512 × 512 outputs, 50 Euler steps, guidance scale 7.5 and a seeded CPU generator. The GenEval prompts were supplied in their frozen English form. [Model release](https://huggingface.co/Midu/chinese-style-stable-diffusion-2-v0.1/tree/e72171a8be05efab9a0de8e48d06cc569cd37217) · [Generation settings](config.json)

```bash
bash tianyi/models/chinese_style_sd2_v0_1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/chinese_style_sd2_v0_1/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.2875**, with 42 of 80 single-object prompts and 1 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model chinese_style_sd2_v0_1
```
