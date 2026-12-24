# Wan2.1 Fun Control 14B Q4_K_M

[Wan2.1 Fun Control](https://huggingface.co/city96/Wan2.1-Fun-14B-Control-gguf)
uses a control video and a prompt to guide motion. This example follows a
dancer’s pose for 49 frames at 832 × 480 and 16 fps. The workflow uses 30
UniPC steps, CFG 5 and shift 5.

## Inference

Run from the repository root. The first run downloads the Q4_K_M model,
UMT5 text encoder and Wan VAE.

```sh
mkdir -p outputs
curl -fL -o outputs/pose.mp4 https://pai-aigc-photog.oss-cn-hangzhou.aliyuncs.com/cogvideox_fun/asset/v1.1/pose.mp4
bash tianyi/platforms/MLU_590/wan21_fun_control_14b_q4_k_m/run.sh \
    --control /outputs/pose.mp4 --seed 370 \
    --prompt 'A person dances on a stage, full-body view.' \
    --output /outputs/generated.webp
```

## Evaluation

```sh
python3 evaluation/wan21_fun_control_vbench/evaluate_MLU590.py --model wan21_fun_control_14b_q4_k_m
```

The evaluator downloads and checks the pose video, generates a new WebP
on the MLU and scores all 49 frames on the host CPU. The result is the
mean of nine VBench dimensions for this one clip.
