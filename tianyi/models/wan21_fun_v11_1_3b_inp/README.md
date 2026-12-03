# Wan2.1-Fun-V1.1-1.3B-InP

The native InP pipeline takes a text prompt and an empty video mask. The run used BF16, sequential CPU offload and 50 flow-matching steps with guidance scale 6. TeaCache was inactive in the recorded run. Each prompt generates 81 frames at 832 × 480 and 16 fps using the author’s video encoder. [Model release](https://huggingface.co/alibaba-pai/Wan2.1-Fun-V1.1-1.3B-InP/tree/fc913c34361f4ec879e2f9c78b4f11ae50a937d1) · [VideoX-Fun source](https://github.com/aigc-apps/VideoX-Fun/tree/67e3b4b8184ae8ff61ab3e3fbdb68bb817f41515)

```sh
bash tianyi/models/wan21_fun_v11_1_3b_inp/run.sh --prompt 'a car driving down a road' --seed 42 --output /outputs/sample.mp4
```

The archived one-A100 run generated all 15 clips. Its mean across the 16 official VBench dimensions was **0.5851952187655831**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan21_fun_v11_1_3b_inp
```
