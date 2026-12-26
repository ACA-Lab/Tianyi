# Remade Electrify on MLU590

Remade Electrify is a Wan2.1 I2V 14B LoRA that adds a stylized electricity effect to an image-conditioned clip. The shared MLU590 image runs the A100 ComfyUI graph with the scaled FP8 base and the adapter at strength 1. Each clip has 49 frames at 832 × 480 and 16 fps, using 30 Euler steps, CFG 6 and shift 5. Weights are fetched from Hugging Face on first use. [Adapter](https://huggingface.co/Remade-AI/Electrify/tree/73ca236b150e305913878c72a4c13f7e73edd6de) · [Workflow](../../../models/remade_electrify/workflow.json)

## Inference

From the repository root, place a reference image at `outputs/remade_electrify/reference.jpg`. The command writes the MP4 alongside it with the default output mount.

```sh
bash tianyi/platforms/MLU_590/remade_electrify/run.sh \
  --image /outputs/remade_electrify/reference.jpg \
  --prompt 'e13c7r1c electricity effect, a glowing arc traces the outline of a toy robot' \
  --seed 42 --output /outputs/remade_electrify/sample.mp4
```

## Evaluation

The evaluator downloads 15 VBench I2V condition images and uses the published prompts verbatim. It checks for 49 decodable frames per video and averages the ten dimension scores. The archived MLU590 run scored **0.855874**. [VBench I2V protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model remade_electrify
```

Videos and `vbench_metrics.json` are saved under `outputs/remade_electrify/vbench-i2v15-mlu590/`.
