# Wan2.1 Motion LoRA Camera Push-In on Ascend 910B

Animate a still image at 1280 × 720 and 25 fps. The runner downloads [Wan2.1](https://huggingface.co/Comfy-Org/Wan-2.1), the [push-in LoRA](https://huggingface.co/lovis93/Motion-Lora-Camera-Push-In-Wan-14B-720p-I2V) and the [LightX2V LoRA](https://huggingface.co/Kijai/WanVideo_comfy).

```bash
bash tianyi/platforms/Ascend_910B/wan21_motion_camera_push_in/run.sh --image tianyi/models/wan21_motion_camera_push_in/bear.jpg --prompt 'a bear in the water' --seed 42 --output /outputs/wan21_motion_camera_push_in/bear.mp4
```

Score 15 clips on CPU with [VBench I2V](../../../../evaluation/vbench_i2v/).

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan21_motion_camera_push_in
```
