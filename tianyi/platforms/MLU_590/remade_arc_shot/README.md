# Remade Arc Shot on MLU590

Remade Arc Shot is a Wan2.1 I2V 14B LoRA that moves the camera around the subject of a reference image. The shared MLU590 image runs the A100 ComfyUI graph with the scaled FP8 base and the adapter at strength 1. Each clip has 49 frames at 832 × 480 and 16 fps, using 30 Euler steps, CFG 6 and shift 5. Weights are fetched from Hugging Face on first use. [Adapter](https://huggingface.co/Remade-AI/Arc_shot/tree/6b932e0290cb9a811e789f4d1e0ffa3aa64ec796) · [Workflow](../../../models/remade_arc_shot/workflow.json)

## Inference

From the repository root, place a reference image at `outputs/remade_arc_shot/reference.jpg`. The command writes the MP4 alongside it with the default output mount.

```sh
bash tianyi/platforms/MLU_590/remade_arc_shot/run.sh \
  --image /outputs/remade_arc_shot/reference.jpg \
  --prompt '34Ar2c, the camera arcs around a sculpture in a sunlit courtyard' \
  --seed 42 --output /outputs/remade_arc_shot/sample.mp4
```

## Evaluation

The evaluator downloads 15 VBench I2V condition images and uses the published prompts verbatim. It checks for 49 decodable frames per video and averages the ten dimension scores. The archived MLU590 run scored **0.842674**. [VBench I2V protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model remade_arc_shot
```

Videos and `vbench_metrics.json` are saved under `outputs/remade_arc_shot/vbench-i2v15-mlu590/`.
