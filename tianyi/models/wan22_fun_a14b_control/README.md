# Wan2.2-Fun-A14B-Control

Generate 81 frames at 480 × 832 and 16 fps on a single A100. The official pose video supplies the motion. The input image enters the reference-image encoder. [Model release](https://huggingface.co/alibaba-pai/Wan2.2-Fun-A14B-Control/tree/297be6d520f54908e124be0298e2317ee50ffdf4) · [VideoX-Fun source](https://github.com/aigc-apps/VideoX-Fun/tree/67e3b4b8184ae8ff61ab3e3fbdb68bb817f41515)

The archived run uses BF16, 50 flow-matching steps, guidance scale 6, TeaCache and model CPU offload. [Inference settings](config.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/wan22_fun_a14b_control/run.sh --image /workspace/tianyi/models/wan22_fun_a14b_control/bear.jpg --prompt 'a brown bear in the water' --seed 42 --output /outputs/wan22_fun_a14b_control/sample.mp4
```

All 15 archived image-to-video clips decoded successfully. The mean across the 10 VBench dimensions was **0.887496**. Run the full protocol from the repository root. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model wan22_fun_a14b_control
```
