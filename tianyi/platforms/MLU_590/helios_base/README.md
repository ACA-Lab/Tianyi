# Helios-Base on MLU590

Helios-Base generates video from a text prompt. The A100 and MLU590 runs share the BF16 checkpoint, four denoising steps, guidance 4 and a CPU random generator. Each clip has 33 frames at 448 × 256 and 16 fps. On the 80 GB MLU590, the three learned components stay on device while the scheduler keeps its FP64 state on CPU. [Checkpoint and settings](../../../models/helios_base/config.json)

```bash
bash tianyi/platforms/MLU_590/helios_base/run.sh \
    --prompt "a person swimming in the ocean" --seed 42 --output /outputs/helios_base.mp4
```

The 15-prompt VBench runs scored **0.605625** on MLU590 and **0.585538** on A100. Both entries pass native float frames to the same H.264 encoder settings. [VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model helios_base
```
