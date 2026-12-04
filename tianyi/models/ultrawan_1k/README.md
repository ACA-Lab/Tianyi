# UltraWan 1K

The runner downloads the [UltraWan 1K LoRA](https://huggingface.co/APRIL-AIGC/UltraWan/tree/a0306a75235c08a8fb603df08d6b605c53138c5b) and [Wan2.1 1.3B base](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a). DiffSynth applies the LoRA at 0.25 and generates 81 frames at 1920 × 1088 and 30 fps. The single-A100 route uses BF16, 50 denoising steps and a tiled VAE.

```bash
bash tianyi/models/ultrawan_1k/run.sh \
    --prompt "A dog runs across a meadow" --seed 42 --output outputs/ultrawan_1k/meadow.mp4
```

The archived [VBench T2V](../../../evaluation/vbench_t2v/README.md) run scored **0.693477** across 16 dimensions on 15 prompts.

```bash
python3 evaluation/vbench_t2v/evaluate.py --model ultrawan_1k
```
