# SDXL StickerSheet on MetaX C500

StickerSheet is a LoRA for generating sticker-sheet images with SDXL. The runner downloads the base model and adapter from Hugging Face, loads both in FP16 and appends ` StickerSheet` to the prompt. It generates 512 × 512 images with 50 Euler steps and guidance 7.5. [StickerSheet LoRA][lora] · [SDXL base][base]

## Inference

Build the [shared C500 image][image] and select a card.

~~~sh
tianyi/platforms/MUXI_C500/sdxl_sticker_sheet/run.sh \
  --prompt 'a sticker sheet of cats' --seed 42 --output /outputs/cats.png
~~~

## Evaluation

[GenEval][evaluation] uses CPU seeds 42–141 and scores one image per prompt for the first 100 prompts.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_sticker_sheet
~~~

[lora]: https://huggingface.co/Norod78/SDXL-StickerSheet-Lora/tree/18cb1c4cb7bc007ec6b6935dab27280f2e401b8a
[base]: https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b
[image]: ../README.md#setup
[evaluation]: ../../../../evaluation/geneval/README.md
