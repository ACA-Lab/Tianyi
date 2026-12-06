# Remade Inflate on MLU590

Inflate is a Wan2.1 I2V 14B LoRA that makes an object appear to inflate over the course of the clip. The shared image downloads the scaled FP8 base and adapter from Hugging Face. The ComfyUI workflow applies the adapter at strength 1 and uses 30 Euler steps with CFG 6. It renders 33 PNG frames at 480 × 320 and encodes them to an 8 fps H.264 clip. [Adapter](https://huggingface.co/Remade-AI/Inflate/tree/18bfff8b5b38af3ebb25d00c2a1b4fdee89eb4e4) · [Workflow](../../../models/remade_wan_i2v.json)

## Inference

From the repository root, put a reference image at `outputs/remade_inflate/reference.jpg`. The command writes the MP4 alongside it with the default output mount.

```sh
bash tianyi/platforms/MLU_590/remade_inflate/run.sh \
  --image /outputs/remade_inflate/reference.jpg \
  --prompt 'a small balloon gradually inflates beside a window' \
  --seed 42 --output /outputs/remade_inflate/sample.mp4
```

## Evaluation

The evaluator downloads the 15 VBench I2V condition images and uses their published prompts. It checks for 33 decodable frames in each video and averages the ten dimension scores. The archived MLU590 run scored **0.785383** on this 15-video subset. [VBench I2V protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model remade_inflate
```

Videos and `vbench_metrics.json` are saved under `outputs/remade_inflate/vbench-i2v15-mlu590/`.
