# AnyFlow FAR Wan 1.3B

Generate 81 frames at 832 × 480 in four steps and encode at 16 fps. The FAR pipeline uses the BF16 transformer with its FP32 layers, an FP32 VAE and model CPU offload. Its generator runs on CUDA. [Checkpoint](https://huggingface.co/nvidia/AnyFlow-FAR-Wan2.1-1.3B-Diffusers/tree/915af337434035df8545797ecc910d79fa78cf29) · [AnyFlow](https://github.com/NVlabs/AnyFlow)

```sh
bash tianyi/models/anyflow_far_wan_13b/run.sh --prompt "a person swimming in ocean" --seed 42 --output /outputs/anyflow_far_wan_13b.mp4
```

The one-A100 run produced 15 videos. The mean across the 16 VBench T2V dimensions was **0.721789**. [VBench protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model anyflow_far_wan_13b
```
