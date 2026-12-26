# Wan2.1 Motion Camera Push-In on MLU590

[Wan2.1 Motion Camera Push-In](https://huggingface.co/lovis93/Motion-Lora-Camera-Push-In-Wan-14B-720p-I2V/tree/d1e820b5af1d7485ce5cc93aabe101ea8c933002) moves the camera toward the subject. The runner prefixes the prompt with `Push-in camera,` and pairs the motion adapter with the LightX2V distillation LoRA for four Euler steps at CFG 2.

## Inference

The runner downloads the pinned weights and uses the [A100 workflow](../../../models/wan21_motion_camera_push_in/workflow.json).

Example input · [bear.jpg](../../../models/wan21_motion_camera_push_in/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/wan21_motion_camera_push_in/run.sh \
  --image /workspace/tianyi/models/wan21_motion_camera_push_in/bear.jpg \
  --prompt 'a bear in the water' \
  --seed 42 --output /outputs/wan21_motion_camera_push_in/sample.mp4
```

## VBench I2V

The evaluator downloads the [15 reference images and prompts](../../../../evaluation/vbench_i2v/README.md) and generates a clip for each pair.
The archived clips contain 81 frames at 1280 × 720 and 25 fps.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan21_motion_camera_push_in
```

The mean across ten dimensions was **0.891221** on MLU590 and **0.870819** on A100.
Per-dimension scores are in `outputs/wan21_motion_camera_push_in/vbench-i2v15-mlu590/vbench_metrics.json`.
