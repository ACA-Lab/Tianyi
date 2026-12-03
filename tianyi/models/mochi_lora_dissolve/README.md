# Mochi Dissolve LoRA

Apply the dissolve LoRA at weight 1 to the BF16 Mochi variant. The one-A100 run used model CPU offload and VAE tiling. The A100 evaluation used 64 steps and guidance 6. Each clip has 37 frames at 848 × 480 and 8 FPS. [Published weights](https://huggingface.co/sayakpaul/mochi-lora-dissolve/tree/6ea7c38956f59da98bd5e451ca9889ee00328543) · [Sampling settings](config.json)

```bash
bash tianyi/models/mochi_lora_dissolve/run.sh --prompt 'a person swimming in the ocean' --seed 42 --output /outputs/mochi_lora_dissolve/swimmer.mp4
```

All 15 videos decoded. The mean over the 16 VBench dimensions was **0.675083**. [VBench evaluation](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model mochi_lora_dissolve
```
