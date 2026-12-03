# AnyFlow Wan 1.3B

Generate 81 frames at 832 × 480 in four steps and encode at 16 fps. The complete Wan pipeline is cast to BF16 and stays on the GPU. A CUDA generator drives sampling, and float pixels are truncated when exported. [Checkpoint](https://huggingface.co/nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers/tree/4c2ec05c7fa4dbafbca131ad32430905c7ff2974) · [AnyFlow](https://github.com/NVlabs/AnyFlow)

```sh
bash tianyi/models/anyflow_wan_13b/run.sh --prompt "a person swimming in ocean" --seed 42 --output /outputs/anyflow_wan_13b.mp4
```

The one-A100 run produced 15 videos. The mean across the 16 VBench T2V dimensions was **0.686506**. [VBench protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model anyflow_wan_13b
```
