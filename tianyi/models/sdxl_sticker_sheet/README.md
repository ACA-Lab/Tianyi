# SDXL StickerSheet

The A100 run applied SDXL StickerSheet to SDXL Base 1.0 at the default LoRA scale. It used 512 × 512 output, FP16, Euler sampling, 50 steps, guidance 7.5 and a CPU noise generator. [Adapter](https://huggingface.co/Norod78/SDXL-StickerSheet-Lora/tree/18cb1c4cb7bc007ec6b6935dab27280f2e401b8a)

```sh
bash tianyi/models/sdxl_sticker_sheet/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sdxl_sticker_sheet/bench.png
python3 evaluation/geneval/evaluate.py --model sdxl_sticker_sheet
```

GenEval accepted 39/80 single-object images and 4/20 two-object images. The category mean was **0.34375**. [Evaluation](../../../evaluation/geneval)
