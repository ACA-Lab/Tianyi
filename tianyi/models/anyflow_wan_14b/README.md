# AnyFlow Wan 14B

Generate 81 frames at 832 × 480 in four steps and encode at 16 fps. The Wan pipeline uses the author’s FAR transformer, sequential CPU offload, a tiled VAE and a CPU generator. The author’s Diffusers exporter writes each clip. [Checkpoint](https://huggingface.co/nvidia/AnyFlow-Wan2.1-T2V-14B-Diffusers/tree/ed91e001c08a88df8bbdc18f29b43b8078459627) · [AnyFlow](https://github.com/NVlabs/AnyFlow)

```sh
bash tianyi/models/anyflow_wan_14b/run.sh --prompt "a person swimming in ocean" --seed 42 --output /outputs/anyflow_wan_14b.mp4
```

The one-A100 run produced 15 videos. The mean across the 16 VBench T2V dimensions was **0.707842**. [VBench protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model anyflow_wan_14b
```
