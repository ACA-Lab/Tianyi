# Wan2.1-Fun-V1.1-1.3B-Control-Camera

Use the native text-to-video route to generate 81 frames at 832 × 480 and 16 fps on one A100. Each frozen text prompt uses the same official Pan Left camera trajectory, without a start image. [Model release](https://huggingface.co/alibaba-pai/Wan2.1-Fun-V1.1-1.3B-Control-Camera/tree/ec24a603095af84616122a2ac309ffd3c82f869d) · [VideoX-Fun source](https://github.com/aigc-apps/VideoX-Fun/tree/67e3b4b8184ae8ff61ab3e3fbdb68bb817f41515)

The recorded run used BF16, 50 flow-matching steps, guidance scale 6 and full-model CUDA placement. TeaCache uses the author’s 1.3B coefficients. [Inference settings](config.json)

```sh
bash tianyi/models/wan21_fun_v11_1_3b_control_camera/run.sh --prompt 'a car driving down a road' --seed 42 --output /outputs/wan21_fun_v11_1_3b_control_camera/sample.mp4
```

All 15 archived videos decoded successfully. The mean over the 16 official VBench dimensions was **0.676705**. Run the full evaluation from the repository root. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan21_fun_v11_1_3b_control_camera
```
