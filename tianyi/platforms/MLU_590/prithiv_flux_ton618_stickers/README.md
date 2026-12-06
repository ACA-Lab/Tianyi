# Ton618 Only Stickers LoRA on MLU590

This FLUX.1-dev LoRA generates sticker-style illustrations. The MLU recipe applies the adapter to FLUX.1-dev in FP16. It generates 1024 × 1024 images with 28 steps, guidance 3.5 and CPU-seeded noise. [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/summary) · [LoRA](https://huggingface.co/prithivMLmods/Ton618-Only-Stickers-Flux-LoRA/blob/e807d7f5734cfbdd019f659b8e2a86e1af7fd81c/only-stickers.safetensors)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the base model and adapter from the linked repositories. With the default output mount, this command writes `outputs/prithiv_flux_ton618_stickers/sample.png`.

```sh
bash tianyi/platforms/MLU_590/prithiv_flux_ton618_stickers/run.sh \
  --prompt 'a die-cut sticker of a red mushroom and small yellow stars' --seed 42 --output /outputs/prithiv_flux_ton618_stickers/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.91875**, with 79/80 and 17/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model prithiv_flux_ton618_stickers
```

Images, detector results and `geneval_metrics.json` go to `outputs/prithiv_flux_ton618_stickers/geneval100-mlu590/`.
