# SDXL StickerSheet on MetaX C500

StickerSheet is a LoRA for generating sticker-sheet images with SDXL. The inference entry point downloads the base model and loads the adapter in FP16. It generates 512 × 512 images with 50 Euler steps and guidance 7.5. [StickerSheet LoRA][lora] · [SDXL base][base]

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE`.

~~~sh
tianyi/platforms/MUXI_C500/sdxl_sticker_sheet/run.sh \
  --prompt 'a sticker sheet of cats' --seed 42 --output /outputs/cats.png
~~~

The [GenEval evaluation][evaluation] generates and scores one image for each of the 100 frozen prompts.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_sticker_sheet
~~~

[lora]: https://huggingface.co/Norod78/SDXL-StickerSheet-Lora/tree/18cb1c4cb7bc007ec6b6935dab27280f2e401b8a
[base]: https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b
[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[evaluation]: ../../../../evaluation/geneval/README.md
