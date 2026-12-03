# T2V Sketch Checkpoint 2500

Use the sketch checkpoint’s trained 3D UNet with its text encoder, VAE and DDIM scheduler in FP16 on one A100. The A100 evaluation used 30 steps and guidance 8. Each clip has 12 frames at 384 × 256 and 4 FPS. [Published weights](https://huggingface.co/Hmrishav/t2v_sketch-lora/tree/049249c7d851c41036e610317a6e1b902baf771c) · [Sampling settings](config.json)

```bash
bash tianyi/models/t2v_sketch_checkpoint/run.sh --prompt 'a person swimming in the ocean' --seed 42 --output /outputs/t2v_sketch_checkpoint/swimmer.mp4
```

All 15 videos decoded. The mean over the 16 VBench dimensions was **0.581961**. [VBench evaluation](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model t2v_sketch_checkpoint
```
