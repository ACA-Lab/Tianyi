# MemFlow

MemFlow runs on one A100 with the author's base checkpoint, LoRA and Wan 2.1 components in BF16. See the [author code](https://github.com/KlingAIResearch/MemFlow/tree/7ed514771f5add2af7cc60889e8310ce2b70ab1e) and [checkpoints and settings](config.json).

```bash
bash tianyi/models/memflow/run.sh --prompt "A boat drifts across a lake" --output /outputs/boat.mp4
python3 evaluation/vbench_t2v/evaluate.py --model memflow
```

The archived score is **0.6761922143100959**, the mean of 16 VBench dimensions on the 15-prompt A100 subset. This short-window evaluation uses four denoising steps and produces 117 frames at 832 × 480 and 16 fps.

The image adapts the author's Self-Forcing-derived entry point to accept prompts and per-video seeds. The [patch](../../../dockerfiles/memflow-inference.patch) is released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) as indicated in the upstream file.
