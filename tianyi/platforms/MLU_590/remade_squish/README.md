# Remade Squish on MLU590

Squish is a Wan2.1 I2V 14B LoRA that adds a squash effect to the subject. The shared image downloads the scaled FP8 base and adapter from Hugging Face. The ComfyUI workflow applies the adapter at strength 1 and uses 30 Euler steps with CFG 6. It renders 33 PNG frames at 480 × 320 and encodes them to an 8 fps H.264 clip. [Adapter](https://huggingface.co/Remade-AI/Squish/tree/1e0810850eac92c9a43cd7c7332df321f0d5bcc9) · [Workflow](../../../models/remade_wan_i2v.json)

## Inference

From the repository root, put a reference image at `outputs/remade_squish/reference.jpg`. The command writes the MP4 alongside it with the default output mount.

```sh
bash tianyi/platforms/MLU_590/remade_squish/run.sh \
  --image /outputs/remade_squish/reference.jpg \
  --prompt 'a soft clay figure gently squashes flat on a table' \
  --seed 42 --output /outputs/remade_squish/sample.mp4
```

## Evaluation

The evaluator downloads the 15 VBench I2V condition images and uses their published prompts. It checks for 33 decodable frames in each video and averages the ten dimension scores. The archived MLU590 run scored **0.766105** on this 15-video subset. [VBench I2V protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model remade_squish
```

Videos and `vbench_metrics.json` are saved under `outputs/remade_squish/vbench-i2v15-mlu590/`.
