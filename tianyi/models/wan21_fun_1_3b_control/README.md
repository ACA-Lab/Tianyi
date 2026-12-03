# Wan2.1-Fun-1.3B-Control

Use the native text-to-video route to generate 17 frames at 320 × 576 and 8 fps on one A100. All optional control, camera and reference inputs are empty. [Model release](https://huggingface.co/alibaba-pai/Wan2.1-Fun-1.3B-Control/tree/ce96ebd52b1134d2c8a903ceb491ab27aa1e5b7c) · [VideoX-Fun source](https://github.com/aigc-apps/VideoX-Fun/tree/67e3b4b8184ae8ff61ab3e3fbdb68bb817f41515)

The recorded run used BF16, 20 flow-matching steps, guidance scale 6, TeaCache and sequential CPU offload with the modulation tensors and rotary frequencies on CUDA. [Inference settings](config.json)

```sh
bash tianyi/models/wan21_fun_1_3b_control/run.sh --prompt 'a car driving down a road' --seed 42 --output /outputs/wan21_fun_1_3b_control/sample.mp4
```

All 15 archived videos decoded successfully. The mean over the 16 official VBench dimensions was **0.649979**. Run the full evaluation from the repository root. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan21_fun_1_3b_control
```
