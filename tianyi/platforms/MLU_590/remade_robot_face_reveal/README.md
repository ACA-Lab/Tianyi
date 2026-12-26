# Remade Robot Face Reveal on MLU590

Robot Face Reveal is a Wan2.1 I2V 14B LoRA that adds a robot face reveal effect. The shared image downloads the scaled FP8 base and adapter from Hugging Face. The ComfyUI workflow applies the adapter at strength 1 and uses 30 Euler steps with CFG 6. It renders 33 PNG frames at 480 × 320 and encodes them to an 8 fps H.264 clip. [Adapter](https://huggingface.co/Remade-AI/Robot-Face-Reveal/tree/5fdcf9c3b1ee3db52f5c9aaa7ce71c5b9b840bf3) · [Workflow](../../../models/remade_wan_i2v.json)

## Inference

Example input · [bear.jpg](../../../models/remade_robot_face_reveal/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/remade_robot_face_reveal/run.sh \
  --image /workspace/tianyi/models/remade_robot_face_reveal/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/remade_robot_face_reveal/sample.mp4
```

## Evaluation

The evaluator downloads the 15 VBench I2V condition images and uses their published prompts. It checks for 33 decodable frames in each video and averages the ten dimension scores. The archived MLU590 run scored **0.748243** on this 15-video subset. [VBench I2V protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model remade_robot_face_reveal
```

Videos and `vbench_metrics.json` are saved under `outputs/remade_robot_face_reveal/vbench-i2v15-mlu590/`.
