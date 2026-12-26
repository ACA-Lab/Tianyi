# Remade Kissing on MLU590

Remade Kissing is a Wan2.1 I2V 14B LoRA that animates two people leaning in for a kiss. The shared MLU590 image runs the A100 ComfyUI graph with the scaled FP8 base and the adapter at strength 1. Each clip has 49 frames at 832 × 480 and 16 fps, using 30 Euler steps, CFG 6 and shift 5. Weights are fetched from Hugging Face on first use. [Adapter](https://huggingface.co/Remade-AI/kissing/tree/32dafdc694b3534b5ff36edb1fb70e95ede3cec6) · [Workflow](../../../models/remade_kissing/workflow.json)

## Inference

From the repository root, place a reference image at `outputs/remade_kissing/reference.jpg`. The command writes the MP4 alongside it with the default output mount.

```sh
bash tianyi/platforms/MLU_590/remade_kissing/run.sh \
  --image /outputs/remade_kissing/reference.jpg \
  --prompt 'k144ing kissing, a couple leans in for a kiss against a sunset skyline' \
  --seed 42 --output /outputs/remade_kissing/sample.mp4
```

## Evaluation

The evaluator downloads 15 VBench I2V condition images and uses the published prompts verbatim. It checks for 49 decodable frames per video and averages the ten dimension scores. The archived MLU590 run scored **0.823381**. [VBench I2V protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model remade_kissing
```

Videos and `vbench_metrics.json` are saved under `outputs/remade_kissing/vbench-i2v15-mlu590/`.
