# Wan2.2-Fun-5B-Control

Generate 121 frames at 704 × 1280 and 24 fps on a single A100. The official pose video provides the motion. The input image enters the reference-image encoder. [Model release](https://huggingface.co/alibaba-pai/Wan2.2-Fun-5B-Control/tree/b8bc1a65ab71d054ba4636dc0dac104aa4df2686) · [VideoX-Fun source](https://github.com/aigc-apps/VideoX-Fun/tree/67e3b4b8184ae8ff61ab3e3fbdb68bb817f41515)

The archived run uses BF16, 40 flow-matching steps, guidance scale 6, TeaCache and sequential CPU offload. [Inference settings](config.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/wan22_fun_5b_control/run.sh --image /workspace/tianyi/models/wan22_fun_5b_control/bear.jpg --prompt 'a brown bear in the water' --seed 42 --output /outputs/wan22_fun_5b_control/sample.mp4
```

All 15 archived image-to-video clips decoded successfully. The mean across the 10 VBench dimensions was **0.8292931820571099**. Run the full protocol from the repository root. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model wan22_fun_5b_control
```
