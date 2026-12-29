# Pixel Art Style on Ascend 910B

The runner downloads [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) and the [Pixel Art Style LoRA](https://huggingface.co/tarn59/pixel_art_style_lora_z_image_turbo/tree/0a5092d1619664d94a5a36784f92db84b3ae62bd). It applies the adapter at scale 1 and generates 512 × 512 images in eight steps.

```bash
bash tianyi/platforms/Ascend_910B/pixel_art_z_image_turbo/run.sh --prompt 'a small lighthouse on a rocky island' --seed 42 --output /outputs/pixel_art_z_image_turbo/lighthouse.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model pixel_art_z_image_turbo
```
