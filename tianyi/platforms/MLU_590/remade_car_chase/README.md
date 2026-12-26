# Remade Car Chase on MLU590

Remade Car Chase is a Wan2.1 I2V 14B LoRA that animates a vehicle scene with a moving chase-camera view. The shared MLU590 image runs the A100 ComfyUI graph with the scaled FP8 base and the adapter at strength 1. Each clip has 49 frames at 832 × 480 and 16 fps, using 30 Euler steps, CFG 6 and shift 5. Weights are fetched from Hugging Face on first use. [Adapter](https://huggingface.co/Remade-AI/Car-chase/tree/93b9df5cd86aefe65f79d6d1a449bbe05229a9cd) · [Workflow](../../../models/remade_car_chase/workflow.json)

## Inference

From the repository root, place a reference image at `outputs/remade_car_chase/reference.jpg`. The command writes the MP4 alongside it with the default output mount.

```sh
bash tianyi/platforms/MLU_590/remade_car_chase/run.sh \
  --image /outputs/remade_car_chase/reference.jpg \
  --prompt 'c4r ch4s3 car chase, a tracking shot of two toy cars on a miniature road' \
  --seed 42 --output /outputs/remade_car_chase/sample.mp4
```

## Evaluation

The evaluator downloads 15 VBench I2V condition images and uses the published prompts verbatim. It checks for 49 decodable frames per video and averages the ten dimension scores. The archived MLU590 run scored **0.801123**. [VBench I2V protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model remade_car_chase
```

Videos and `vbench_metrics.json` are saved under `outputs/remade_car_chase/vbench-i2v15-mlu590/`.
