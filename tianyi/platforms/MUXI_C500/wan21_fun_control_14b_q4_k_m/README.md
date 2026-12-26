# Wan2.1 Fun Control 14B Q4_K_M on MetaX C500

Wan2.1 Fun Control generates a video from a control clip and a text prompt.
The C500 launcher uses the A100 ComfyUI workflow with the city96 Q4_K_M
GGUF, the Wan 2.1 text encoder and VAE. The workflow produces a 49-frame
WebP at 832 × 480 and 16 fps with 30 UniPC steps and guidance 5.
[Published GGUF](https://huggingface.co/city96/Wan2.1-Fun-14B-Control-gguf)

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated card. The launcher downloads
the GGUF, text encoder and VAE on first use.

```sh
mkdir -p outputs
curl -fL -o outputs/pose.mp4 \
  https://pai-aigc-photog.oss-cn-hangzhou.aliyuncs.com/cogvideox_fun/asset/v1.1/pose.mp4
bash tianyi/platforms/MUXI_C500/wan21_fun_control_14b_q4_k_m/run.sh \
  --control /outputs/pose.mp4 --seed 370 \
  --prompt 'A person dances on a stage, full-body view.' \
  --output /outputs/generated.webp
```

## Evaluation

Run the [VBench evaluation](../../../../evaluation/wan21_fun_control_vbench/README.md)
with the prompt used for inference.

```sh
TIANYI_MUXI_PYTHONPATH=/opt/tianyi/vbench-runtime/lib/python3.10/site-packages \
  bash scripts/run_muxic500.sh --cpu -m evaluation.wan21_fun_control_vbench.evaluate_MUXIC500 \
  --video /outputs/generated.webp --output /outputs/vbench_metrics.json \
  --prompt 'A person dances on a stage, full-body view.'
```
