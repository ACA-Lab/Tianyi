# Wan2.1 Motion LoRA Camera Push-In

Animate a reference with the Wan2.1 14B 720p transformer, the camera push-in LoRA and the LightX2V step-distillation LoRA. The adapter prepended `Push-in camera, ` to each prompt. The A100 run center-cropped each reference with nearest-exact resizing, used four Euler steps at CFG 2 and wrote 81 frames at 1280 × 720 and 25 FPS. [Motion LoRA](https://huggingface.co/lovis93/Motion-Lora-Camera-Push-In-Wan-14B-720p-I2V/tree/d1e820b5af1d7485ce5cc93aabe101ea8c933002) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```bash
bash tianyi/models/wan21_motion_camera_push_in/run.sh --image /workspace/tianyi/models/wan21_motion_camera_push_in/bear.jpg --prompt 'a bear in the water' --seed 42 --output /outputs/wan21_motion_camera_push_in/bear.mp4
```

All 15 clips decoded. The mean over the 10 VBench I2V dimensions was **0.870819**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```bash
python3 evaluation/vbench_i2v/evaluate.py --model wan21_motion_camera_push_in
```
