# Storyboard Sketch on MLU590

[Storyboard Sketch](https://huggingface.co/blink7630/storyboard-sketch) turns
text into grayscale storyboard drawings. The [SDXL settings](../../../models/storyboard_sketch/config.json)
use LoRA strength 0.8 and add `storyboard sketch of` to the prompt.

## Inference

The first run downloads SDXL Base 1.0 from ModelScope and the LoRA from
Hugging Face. The MLU runs 20 Euler steps at 512 × 512 with guidance 5.
The CPU draws the initial noise and applies Euler’s scalar to the predicted
noise at each step.

```bash
bash tianyi/platforms/MLU_590/storyboard_sketch/run.sh \
  --prompt 'a cyclist crossing a bridge' --seed 42 --output /outputs/storyboard_sketch.png
```

## GenEval

The MLU generates one image per prompt for the first 100 prompts with
seeds 42–141. [GenEval](../../../../evaluation/geneval/README.md) scores
the images on the CPU in the same container image.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model storyboard_sketch
```
