# Wan2.1-Fun-14B-Control

Use the native text-to-video route to generate 49 frames at 576 × 832 and 16 fps on one A100. All optional control, camera and reference inputs are empty. [Model release](https://huggingface.co/alibaba-pai/Wan2.1-Fun-14B-Control/tree/4f5b7cbba88ad8da3043907d393ee19b1e725f5c) · [VideoX-Fun source](https://github.com/aigc-apps/VideoX-Fun/tree/67e3b4b8184ae8ff61ab3e3fbdb68bb817f41515)

The recorded run used BF16, 50 flow-matching steps, guidance scale 6, TeaCache and model CPU offload and FlashAttention 2.7.4.post1. [Inference settings](config.json)

```sh
bash tianyi/models/wan21_fun_14b_control/run.sh --prompt 'a car driving down a road' --seed 42 --output /outputs/wan21_fun_14b_control/sample.mp4
```

All 15 archived videos decoded successfully. The mean over the 16 official VBench dimensions was **0.62311**. Run the full evaluation from the repository root. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan21_fun_14b_control
```
