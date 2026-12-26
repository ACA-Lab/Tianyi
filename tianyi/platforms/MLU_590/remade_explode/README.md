# Remade Explode on MLU590

Remade Explode is a Wan2.1 I2V 14B LoRA that adds a stylized burst effect to an image-conditioned clip. The shared MLU590 image runs the A100 ComfyUI graph with the scaled FP8 base and the adapter at strength 1. Each clip has 49 frames at 832 × 480 and 16 fps, using 30 Euler steps, CFG 6 and shift 5. Weights are fetched from Hugging Face on first use. [Adapter](https://huggingface.co/Remade-AI/Explode/tree/bf9da953b780d86d966e4b67d1084fb252367b4c) · [Workflow](../../../models/remade_explode/workflow.json)

## Inference

From the repository root, place a reference image at `outputs/remade_explode/reference.jpg`. The command writes the MP4 alongside it with the default output mount.

```sh
bash tianyi/platforms/MLU_590/remade_explode/run.sh \
  --image /outputs/remade_explode/reference.jpg \
  --prompt '3xp105ion huge explosion, a cartoon balloon bursts into colorful confetti' \
  --seed 42 --output /outputs/remade_explode/sample.mp4
```

## Evaluation

The evaluator downloads 15 VBench I2V condition images and uses the published prompts verbatim. It checks for 49 decodable frames per video and averages the ten dimension scores. The archived MLU590 run scored **0.838287**. [VBench I2V protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model remade_explode
```

Videos and `vbench_metrics.json` are saved under `outputs/remade_explode/vbench-i2v15-mlu590/`.
