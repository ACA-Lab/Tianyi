# SvenN SDXL Emoji on MLU590

SvenN SDXL Emoji is an SDXL LoRA for emoji images. This adaptation keeps the FP16 rounding used by the qualified UNet GroupNorm path. GenEval uses 512 × 512 images, 50 Euler steps, guidance 7.5 and CPU seeds. [LoRA](https://huggingface.co/SvenN/sdxl-emoji/tree/e9181e87e94a02978490cb3975b1549b0e33559f)

## Inference

```sh
tianyi/platforms/MLU_590/svenn_sdxl_emoji/run.sh \
    --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model svenn_sdxl_emoji
```
