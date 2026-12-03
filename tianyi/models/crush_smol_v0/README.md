# Crush Smol v0

Use the full fine-tuned BF16 transformer with the CogVideoX-5B text encoder and tiled VAE. The A100 run used model CPU offload. The A100 evaluation used 50 steps and guidance 6. Each clip has 81 frames at 768 × 512 and 25 FPS. [Published weights](https://huggingface.co/finetrainers/crush-smol-v0/tree/ac213ac5a4c3491f4b909e751d89a641eb9feed9) · [Sampling settings](config.json)

```bash
bash tianyi/models/crush_smol_v0/run.sh --prompt 'a person swimming in the ocean' --seed 42 --output /outputs/crush_smol_v0/swimmer.mp4
```

All 15 videos decoded. The mean over the 16 VBench dimensions was **0.620957**. [VBench evaluation](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model crush_smol_v0
```
