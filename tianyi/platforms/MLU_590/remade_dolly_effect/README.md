# Remade Dolly Effect on MLU590

Dolly Effect is a Wan2.1 I2V 14B LoRA that moves the camera toward or away from the subject. The shared image downloads the scaled FP8 base and adapter from Hugging Face. The ComfyUI workflow applies the adapter at strength 1 and uses 30 Euler steps with CFG 6. It renders 33 PNG frames at 480 × 320 and encodes them to an 8 fps H.264 clip. [Adapter](https://huggingface.co/Remade-AI/Dolly-Effect/tree/167cfef3454765d61b799f606aff8766e065fd4d) · [Workflow](../../../models/remade_wan_i2v.json)

## Inference

From the repository root, put a reference image at `outputs/remade_dolly_effect/reference.jpg`. The command writes the MP4 alongside it with the default output mount.

```sh
bash tianyi/platforms/MLU_590/remade_dolly_effect/run.sh \
  --image /outputs/remade_dolly_effect/reference.jpg \
  --prompt 'a slow camera push toward a lantern on a wooden table' \
  --seed 42 --output /outputs/remade_dolly_effect/sample.mp4
```

## Evaluation

The evaluator downloads the 15 VBench I2V condition images and uses their published prompts. It checks for 33 decodable frames in each video and averages the ten dimension scores. The archived MLU590 run scored **0.801088** on this 15-video subset. [VBench I2V protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model remade_dolly_effect
```

Videos and `vbench_metrics.json` are saved under `outputs/remade_dolly_effect/vbench-i2v15-mlu590/`.
