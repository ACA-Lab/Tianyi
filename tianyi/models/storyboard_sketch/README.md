# Storyboard Sketch

[Storyboard Sketch](https://huggingface.co/blink7630/storyboard-sketch) is an
SDXL LoRA for grayscale storyboard drawings. The runner adds the trigger
`storyboard sketch of` to each prompt and sets the LoRA strength to 0.8.

## Inference

The first run downloads SDXL Base 1.0 from ModelScope and the LoRA from
Hugging Face. The A100 generates a 512 × 512 image with 20 Euler steps
and guidance 5. The CPU draws the initial noise.

```bash
bash tianyi/models/storyboard_sketch/run.sh \
  --prompt 'a cyclist crossing a bridge' --seed 42 --output /outputs/storyboard_sketch.png
```

## GenEval

Generate one image for each of the first 100 prompts with seeds 42–141.
[GenEval](../../../evaluation/geneval/README.md) reports the mean of
single-object and two-object accuracy.

```bash
python3 evaluation/geneval/evaluate.py --model storyboard_sketch
```
