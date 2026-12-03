# Wan2.1-Fun-V1.1-14B-Control

Use the native text-to-video route to generate 49 frames at 576 × 832 and 8 fps on one A100. Each prompt uses the model’s native text-to-video path with empty video, camera and image conditions. [Model release](https://huggingface.co/alibaba-pai/Wan2.1-Fun-V1.1-14B-Control/tree/d4d4513ee56cc9db003780fb1e63feb1b4e0c5d8) · [VideoX-Fun source](https://github.com/aigc-apps/VideoX-Fun/tree/67e3b4b8184ae8ff61ab3e3fbdb68bb817f41515)

The recorded run used BF16, 20 flow-matching steps, guidance scale 6 and sequential CPU offload. The upstream coefficient lookup has no TeaCache preset for the V1.1 14B checkpoint. [Inference settings](config.json)

```sh
bash tianyi/models/wan21_fun_v11_14b_control/run.sh --prompt 'a car driving down a road' --seed 42 --output /outputs/wan21_fun_v11_14b_control/sample.mp4
```

All 15 archived videos decoded successfully. The mean over the 16 official VBench dimensions was **0.61054**. Run the full evaluation from the repository root. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan21_fun_v11_14b_control
```
