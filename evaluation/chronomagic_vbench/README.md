# ChronoMagic CHScore on VBench

```bash
GPU_ID=0 python -m evaluation.chronomagic_vbench.evaluate
```

The evaluator downloads 30 videos from the pinned VBench repair mirror and scores 15 pairs with human motion-smoothness preferences. The higher CHScore wins, and a tie earns half credit. The archived agreement is **10/15 (0.6666666667)**. This evaluation measures agreement between temporal coherence and human judgments of motion smoothness.

Use `--score-only` to recompute agreement from `scores.json`. [VBench video mirror and source terms](https://huggingface.co/datasets/xju-arlab/vbench-repair)

## MetaX C500

Use the [CHScore C500 setup](../../tianyi/platforms/MUXI_C500/chronomagic_chscore/README.md), then run the same 15-pair agreement protocol. Both images use ImageIO 2.37.4 and FFmpeg 7.0.2.

```bash
python3 -m evaluation.chronomagic_vbench.evaluate_MUXIC500
```
