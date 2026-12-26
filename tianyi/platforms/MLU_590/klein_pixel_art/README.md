# Pixel Art LoRA for FLUX.2 Klein 4B on MLU590

[Limbicnation's LoRA](https://huggingface.co/Limbicnation/pixel-art-lora/tree/0ac8e5c3400af68228811edc324721e25fc26777) turns character descriptions into pixel art sprites. Both platforms merge the 86 ComfyUI LoRA updates into [Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294) at strength 1 and decode the image with an FP32 VAE.

Run from the repository root. The first run downloads the base model and adapter from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/klein_pixel_art/run.sh \
    --prompt 'pixel art sprite, a fox in a blue scarf, game asset, transparent background' \
    --seed 42 --output /outputs/fox.png
```

GenEval uses the original 100 prompts and [A100 settings](../../../models/klein_pixel_art/config.json) of 512 × 512 pixels, 50 steps and CPU seeds 42–141. The distilled pipeline ignores the configured guidance scale of 7.5.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model klein_pixel_art
```
