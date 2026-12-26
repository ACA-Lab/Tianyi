# Remade Crash Zoom In on MLU590

Remade Crash Zoom In is a Wan2.1 I2V LoRA that animates a rapid zoom toward the subject. The shared image loads the scaled FP8 weights in FP16 and applies the LoRA at strength 1. The workflow uses 30 Euler steps with CFG 6 and generates 33 frames at 480 × 320 and 8 fps. [Adapter](https://huggingface.co/Remade-AI/Crash-zoom-in/tree/96f8f59bfca64313ad16d7753e78a6b0bda67941)

## Inference

Example input · [bear.jpg](../../../models/remade_crash_zoom_in/bear.jpg)

```sh
tianyi/platforms/MLU_590/remade_crash_zoom_in/run.sh \
  --image /workspace/tianyi/models/remade_crash_zoom_in/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/sample.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model remade_crash_zoom_in
```

The evaluator downloads the 15 VBench I2V condition images and scores the resulting clips on CPU.
