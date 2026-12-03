# AnyFlow FAR Wan 14B

Generate 81 frames at 832 × 480 in four steps and encode at 16 fps. The FAR pipeline keeps its protected transformer layers in FP32 and the remaining parameters in BF16. It uses sequential CPU offload, a tiled VAE and a CUDA generator. [Checkpoint](https://huggingface.co/nvidia/AnyFlow-FAR-Wan2.1-14B-Diffusers/tree/6207c4512a306d2a5a564df66b04a78668923740) · [AnyFlow](https://github.com/NVlabs/AnyFlow)

```sh
bash tianyi/models/anyflow_far_wan_14b/run.sh --prompt "a person swimming in ocean" --seed 42 --output /outputs/anyflow_far_wan_14b.mp4
```

The one-A100 run produced 15 videos. The mean across the 16 VBench T2V dimensions was **0.704897**. [VBench protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model anyflow_far_wan_14b
```
