# Storyboard Sketch on MetaX C500

[Storyboard Sketch](https://huggingface.co/blink7630/storyboard-sketch)
is an SDXL LoRA for grayscale storyboard drawings. The runner adds
`storyboard sketch of` to each prompt and sets the LoRA strength to 0.8.

## Inference

Build the [shared image](../README.md#setup) and set `MUXI_RENDER_DEVICE`
to your assigned card. The first run downloads SDXL Base 1.0 from ModelScope
and the LoRA from Hugging Face. C500 uses FP16 weights, 20 Euler steps and
guidance 5 at 512 × 512. The CPU draws the initial noise. The [A100 loader](../../../models/storyboard_sketch/infer.py)
keeps the adapter active at scale 0.8. C500 tiles the base projections
in CLIP-G and the UNet.

```sh
bash tianyi/platforms/MUXI_C500/storyboard_sketch/run.sh \
  --prompt 'a cyclist crossing a bridge' --seed 42 --output /outputs/storyboard_sketch.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image
for each of the first 100 prompts with seeds 42–141 and averages the
single-object and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model storyboard_sketch
```
