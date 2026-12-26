# Remade Puppy on MLU590

Remade Puppy is a Wan2.1 I2V 14B LoRA that adds a puppy effect to an image-conditioned clip. The shared MLU590 image runs the A100 ComfyUI graph with the scaled FP8 base and the adapter at strength 1. Each clip has 49 frames at 832 × 480 and 16 fps, using 30 Euler steps, CFG 6 and shift 5. Weights are fetched from Hugging Face on first use. [Adapter](https://huggingface.co/Remade-AI/Puppy/tree/24e1d6f9bab4bab7ef4e539ff7730ae03ed01464) · [Workflow](../../../models/remade_puppy/workflow.json)

## Inference

From the repository root, place a reference image at `outputs/remade_puppy/reference.jpg`. The command writes the MP4 alongside it with the default output mount.

```sh
bash tianyi/platforms/MLU_590/remade_puppy/run.sh \
  --image /outputs/remade_puppy/reference.jpg \
  --prompt 'a playful dog looking through an open garden gate' \
  --seed 42 --output /outputs/remade_puppy/sample.mp4
```

## Evaluation

The evaluator downloads 15 VBench I2V condition images. Inference appends `pu11y puppy effect` to each prompt, and VBench scores against the original prompts. It checks for 49 decodable frames per video and averages the ten dimension scores. The archived MLU590 run scored **0.800617**. [VBench I2V protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model remade_puppy
```

Videos and `vbench_metrics.json` are saved under `outputs/remade_puppy/vbench-i2v15-mlu590/`.
