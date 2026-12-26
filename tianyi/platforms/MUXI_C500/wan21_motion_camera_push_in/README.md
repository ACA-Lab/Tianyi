# Wan2.1 Camera Push-In on MetaX C500

This Wan2.1 14B workflow moves the camera toward the subject in a reference
image. It combines the [camera motion LoRA](https://huggingface.co/lovis93/Motion-Lora-Camera-Push-In-Wan-14B-720p-I2V/tree/d1e820b5af1d7485ce5cc93aabe101ea8c933002)
with the LightX2V step-distillation LoRA. The [A100 workflow](../../../models/wan21_motion_camera_push_in/workflow.json)
uses four Euler steps, a beta schedule and CFG 2. Each clip has 81 frames
at 1280 × 720 and 25 fps.

## Inference

[Build the shared image](../whitebox_cartoonizer/README.md#inference) and
set `MUXI_RENDER_DEVICE` to your C500 render node. The runner downloads
[all six model files](../../../models/wan21_motion_camera_push_in/config.json) from Hugging Face
and adds `Push-in camera, ` to the prompt.

Example input · [bear.jpg](../../../models/wan21_motion_camera_push_in/bear.jpg)

```sh
tianyi/platforms/MUXI_C500/wan21_motion_camera_push_in/run.sh \
  --image /workspace/tianyi/models/wan21_motion_camera_push_in/bear.jpg \
  --prompt 'a bear in the water' \
  --seed 42 --output /outputs/bear.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) evaluates 15 clips
with seeds 42–56. The ten-dimension mean was 0.870907 on C500 and 0.870819 on A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_motion_camera_push_in
```
