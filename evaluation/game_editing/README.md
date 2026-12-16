# Game Editing evaluation

The evaluator builds five synthetic G-buffer inputs with FFmpeg at 16 fps.
Both platforms use the same winter scene prompt and CPU seed 0 to generate
one 81-frame clip at 832 × 480 and 15 fps. The score is the mean of ten
VBench custom-input dimensions, including framewise background consistency.
This single scene measures video quality. It does not establish how well the
model preserves real scene geometry or materials.

## A100

Use the [A100 environment](../../tianyi/models/game_editing/README.md).

```sh
GPU_ID=0 python3 -m evaluation.game_editing.evaluate
```

## MUXI_C500

Use the [C500 environment](../../tianyi/platforms/MUXI_C500/game_editing/README.md).
The C500 generates the video and the CPU runs VBench.

```sh
python3 -m evaluation.game_editing.evaluate_MUXIC500
```

Both commands write `generated.mp4` and `vbench_metrics.json` under
`outputs/game_editing`. Use `--output-dir` to keep the runs separate.

| Platform | VBench mean |
| --- | ---: |
| A100 | 0.454332 |
| MUXI_C500 | 0.461750 |
