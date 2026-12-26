# Remade Muscle on MLU590

Muscle is a Wan2.1 I2V 14B LoRA that animates a stylized muscular transformation. The shared image downloads the scaled FP8 base and adapter from Hugging Face. It expands scaled FP8 weights to FP16 as they are loaded. The ComfyUI workflow applies the adapter at strength 1 and uses 30 Euler steps with CFG 6. It renders 33 PNG frames at 480 × 320 and encodes them to an 8 fps H.264 clip. [Adapter](https://huggingface.co/Remade-AI/Muscle/tree/d14dfcb644b12ddacd7d8cd2294572f41d537573) · [Workflow](../../../models/remade_wan_i2v.json)

## Inference

From the repository root, put a reference image at `outputs/remade_muscle/reference.jpg`. The command writes the MP4 alongside it with the default output mount.

```sh
bash tianyi/platforms/MLU_590/remade_muscle/run.sh \
  --image /outputs/remade_muscle/reference.jpg \
  --prompt 'a clay superhero flexes both arms' \
  --seed 42 --output /outputs/remade_muscle/sample.mp4
```

## Evaluation

The evaluator downloads the 15 VBench I2V condition images and uses their published prompts. It checks for 33 decodable frames in each video and averages the ten dimension scores. The archived MLU590 run scored **0.764920** on this 15-video subset. [VBench I2V protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model remade_muscle
```

Videos and `vbench_metrics.json` are saved under `outputs/remade_muscle/vbench-i2v15-mlu590/`.
