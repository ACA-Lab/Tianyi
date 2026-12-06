# Remade Crane Up on MLU590

Remade Crane Up is a Wan2.1 I2V 14B LoRA that animates an upward camera move from a reference image. The shared MLU590 image runs the A100 ComfyUI graph with the scaled FP8 base and the adapter at strength 1. Each clip has 49 frames at 832 × 480 and 16 fps, using 30 Euler steps, CFG 6 and shift 5. Weights are fetched from Hugging Face on first use. [Adapter](https://huggingface.co/Remade-AI/Crane_up/tree/e3484eeca891aae176889e361ce3672a5c1dba51) · [Workflow](../../../models/remade_crane_up/workflow.json)

## Inference

From the repository root, place a reference image at `outputs/remade_crane_up/reference.jpg`. The command writes the MP4 alongside it with the default output mount.

```sh
bash tianyi/platforms/MLU_590/remade_crane_up/run.sh \
  --image /outputs/remade_crane_up/reference.jpg \
  --prompt 'cr4n3 crane up effect, the camera rises above a garden courtyard' \
  --seed 42 --output /outputs/remade_crane_up/sample.mp4
```

## Evaluation

The evaluator downloads 15 VBench I2V condition images and uses the published prompts verbatim. It checks for 49 decodable frames per video and averages the ten dimension scores. The archived MLU590 run scored **0.800598**. [VBench I2V protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model remade_crane_up
```

Videos and `vbench_metrics.json` are saved under `outputs/remade_crane_up/vbench-i2v15-mlu590/`.
