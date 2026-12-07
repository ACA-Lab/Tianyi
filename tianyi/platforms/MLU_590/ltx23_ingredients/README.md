# LTX 2.3 IC-LoRA Ingredients on MLU590

[Ingredients](https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Ingredients/tree/5e7a704da363fad353ba35d078f64e019b9a4d94) uses a reference sheet of people, objects or scenes to generate a video with audio. The shared ComfyUI graph downloads the pinned base, text encoder and LoRAs. It renders 121 frames at 960 × 544 and 24 fps.

## Inference

Place `reference.jpg` in `$PWD/outputs`.

```bash
tianyi/platforms/MLU_590/ltx23_ingredients/run.sh \
    --image /outputs/reference.jpg --prompt 'A hiker walks beside the yak.' \
    --seed 1107 --output /outputs/ingredients.mp4
```

## Evaluation

```bash
python3 evaluation/ltx_ingredients/evaluate_MLU590.py --model ltx23_ingredients
```

The evaluator downloads the author's reference sheet and workflow prompt. It measures a CLIP margin over six attributes using 13 frames from the generated clip. MLU590 scored 0.07411 and A100 scored 0.07537.
