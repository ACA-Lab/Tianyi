# HunyuanPortrait identity evaluation

The 15 cases share one 120-frame author driving clip. Case 0 uses the author's source portrait. Cases 1–14 use the listed frame positions from the driving clip as source portraits. Seeds run from 42 through 56. [Author inputs](https://github.com/Tencent-Hunyuan/HunyuanPortrait/tree/48bae74f79b1ab84e84e95a0ca99d0b176781a80/assets)

```bash
GPU_ID=0 scripts/run_a100.sh a100-cu124-hunyuanportrait \
  python -m evaluation.hunyuan_portrait_identity.evaluate --work-dir /outputs/hunyuan_portrait_identity
```

The evaluator computes ArcFace cosine similarity against the source portrait across 15 evenly spaced frames per cropped video. It averages valid faces within each clip, then averages the clip means. The archived result was **0.9602799863285489**, with all 225 frame comparisons valid. This measures identity preservation on the shared driver. To score existing results on CPU, use `a100-cu124-hunyuanportrait-cpu` and pass `--score-only`.

## MetaX C500

Run the same 15 cases on one C500 with CPU ArcFace scoring.

```sh
python3 -m evaluation.hunyuan_portrait_identity.evaluate_MUXIC500
```

Use `--score-only --output-dir /path/to/run` to score cropped videos in an existing output directory. The C500 acceptance score was **0.960291612148285**, with all 225 frame comparisons valid.
