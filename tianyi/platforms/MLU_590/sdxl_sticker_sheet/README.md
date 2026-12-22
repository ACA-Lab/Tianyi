# SDXL StickerSheet on MLU590

[SDXL StickerSheet](https://huggingface.co/Norod78/SDXL-StickerSheet-Lora) turns a text description into a sheet of illustrated stickers. The MLU590 runner shares the [LoRA and sampling settings](../../../models/sdxl_sticker_sheet/config.json) with A100. It generates 512 × 512 images with 50 Euler steps and guidance 7.5. The runner appends `StickerSheet` to each prompt.

## Inference

Run from the repository root. The first run downloads SDXL Base 1.0 and the LoRA from Hugging Face. Both platforms use a CPU generator for the initial noise, run the UNet in FP16 and decode in FP32.

```bash
bash tianyi/platforms/MLU_590/sdxl_sticker_sheet/run.sh \
    --prompt 'a cheerful orange cat' --seed 42 \
    --output /outputs/sdxl_sticker_sheet/sample.png
```

## GenEval

The [evaluator](../../../../evaluation/geneval/README.md) generates 100 images on MLU590 with seeds 42–141 and scores them on CPU. The mean of the single-object and two-object accuracy rates was **0.22500** on MLU590 and **0.23125** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model sdxl_sticker_sheet
```
