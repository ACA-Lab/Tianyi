# SDXL StickerSheet

[SDXL StickerSheet](https://huggingface.co/Norod78/SDXL-StickerSheet-Lora/tree/18cb1c4cb7bc007ec6b6935dab27280f2e401b8a) turns a text description into a sheet of illustrated stickers. It uses SDXL Base 1.0 with 50 Euler steps, guidance 7.5 and 512 × 512 output. The runner appends `StickerSheet` to each prompt. Both platforms use a CPU generator for the initial noise.

## Inference

```bash
bash tianyi/models/sdxl_sticker_sheet/run.sh --prompt 'a cheerful orange cat' --seed 42 --output /outputs/sdxl_sticker_sheet/sample.png
```

## GenEval

The [100-prompt evaluation](../../../evaluation/geneval/README.md) scored **0.23125** on A100 with the [settings above](config.json).

```bash
python3 evaluation/geneval/evaluate.py --model sdxl_sticker_sheet
```
