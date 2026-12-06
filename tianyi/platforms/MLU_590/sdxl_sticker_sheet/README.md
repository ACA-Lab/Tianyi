# SDXL StickerSheet on MLU590

StickerSheet is an SDXL LoRA for arranging illustrated subjects as a sheet of stickers. The runner applies the adapter at scale 1.0 to SDXL 1.0 in FP16. It generates 512 × 512 images with 50 Euler steps, guidance 7.5 and CPU-seeded noise. [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b) · [LoRA](https://huggingface.co/Norod78/SDXL-StickerSheet-Lora/blob/18cb1c4cb7bc007ec6b6935dab27280f2e401b8a/SDXL-StickerSheet-Lora.safetensors)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the base model and adapter from the linked repositories. With the default output mount, this command writes `outputs/sdxl_sticker_sheet/sample.png`.

```sh
bash tianyi/platforms/MLU_590/sdxl_sticker_sheet/run.sh \
  --prompt 'a sticker sheet of forest animals and mushrooms' --seed 42 --output /outputs/sdxl_sticker_sheet/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.34375**, with 35/80 and 5/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model sdxl_sticker_sheet
```

Images, detector results and `geneval_metrics.json` go to `outputs/sdxl_sticker_sheet/geneval100-mlu590/`.
