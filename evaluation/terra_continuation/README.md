# Terra continuation evaluation

All 15 cases share the author's three road frames and use the first trajectory window from each listed action category. The evaluator generates seven frames per case with seeds 42–56. [Author inputs](https://huggingface.co/turing-motors/Terra/tree/c6cbb419fd2b1b49b4b3fca8373207b33a4f7374/assets) · [Cases](cases.json)

```bash
GPU_ID=0 scripts/run_a100.sh a100-cu124-py310 \
  python -m evaluation.terra_continuation.evaluate --work-dir /outputs/terra_continuation
```

The evaluator averages `1 - RGB MAE / 255` over adjacent generated-frame pairs 3→4, 4→5 and 5→6, then averages the 15 case scores. The archived mean was **0.9596047305560599**. This measures adjacent appearance on a shared initial clip. To score existing clips, use `a100-cu124-py310-cpu` and pass `--score-only`.

## MetaX C500

Set `MUXI_RENDER_DEVICE` to the assigned card and use the
[shared C500 image](../../dockerfiles/Dockerfile_MUXIC500).

```sh
python3 -m evaluation.terra_continuation.evaluate_MUXIC500 --work-dir outputs/terra_continuation
```

Pass `--score-only` to evaluate existing clips on the CPU. With matching
video encoding and the same 45 frame pairs, the mean was **0.95596** on
C500 and **0.95960** on A100.
