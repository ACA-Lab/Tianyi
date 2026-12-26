# Pixel Art Style LoRA for Z-Image-Turbo on MLU590

This LoRA applies a pixel-art style to Z-Image-Turbo. Inference uses the BF16 base model and the unfused adapter at weight 1. The GenEval configuration generates 512 × 512 images with eight steps, guidance 0, and a CPU seed. [Hugging Face](https://huggingface.co/tarn59/pixel_art_style_lora_z_image_turbo/tree/0a5092d1619664d94a5a36784f92db84b3ae62bd) · [Configuration](../../../models/pixel_art_z_image_turbo/config.json)

```sh
bash tianyi/platforms/MLU_590/pixel_art_z_image_turbo/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/pixel_art_z_image_turbo/bench.png
```

The 100-prompt GenEval retest with TF32 matmul disabled scored **0.875** on MLU590. The A100 run also scored **0.875**.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model pixel_art_z_image_turbo
```
