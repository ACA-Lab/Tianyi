# SDXL StickerSheet

[SDXL StickerSheet](https://huggingface.co/Norod78/SDXL-StickerSheet-Lora/tree/18cb1c4cb7bc007ec6b6935dab27280f2e401b8a) turns a text description into a sheet of illustrated stickers. It uses SDXL Base 1.0 with 50 Euler steps, guidance 7.5 and 512 × 512 output. The runner appends `StickerSheet` to each prompt. The seed sets the initial noise on CPU. The A100 runs the diffusion pipeline in FP16.

## Inference

Run from the repository root. The first run downloads the pinned base and adapter from Hugging Face.

```bash
bash tianyi/models/sdxl_sticker_sheet/run.sh --prompt 'a cheerful orange cat' --seed 42 --output /outputs/sdxl_sticker_sheet/sample.png
```

## Evaluation

[GenEval](../../../evaluation/geneval) uses the first 100 prompts with
seeds 42–141. The detector runs on CPU.

```bash
python3 evaluation/geneval/evaluate.py --model sdxl_sticker_sheet
```
