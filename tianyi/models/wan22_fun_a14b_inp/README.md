# Wan2.2-Fun-A14B-InP

Generate 81 frames at 832 × 480 and 16 fps on a single A100. The native input helper places the source image in the first frame and masks the following frames. [Model release](https://huggingface.co/alibaba-pai/Wan2.2-Fun-A14B-InP/tree/2d27b954ae261511085d2c98365729b15d2a235a) · [VideoX-Fun source](https://github.com/aigc-apps/VideoX-Fun/tree/67e3b4b8184ae8ff61ab3e3fbdb68bb817f41515)

The archived run uses BF16, 50 flow-matching steps, guidance scale 6, TeaCache and model CPU offload. [Inference settings](config.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/wan22_fun_a14b_inp/run.sh --image /workspace/tianyi/models/wan22_fun_a14b_inp/bear.jpg --prompt 'a brown bear in the water' --seed 42 --output /outputs/wan22_fun_a14b_inp/sample.mp4
```

All 15 archived image-to-video clips decoded successfully. The mean across the 10 VBench dimensions was **0.883535**. Run the full protocol from the repository root. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model wan22_fun_a14b_inp
```
