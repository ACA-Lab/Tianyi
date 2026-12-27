# Ref2Font V3 paired atlases

This exploratory test uses three fonts released after the model checkpoint. Each font supplies an `Aa` reference and a rendered 71-character target atlas. The pinned SIL OFL 1.1 fonts and license texts download from their original repositories. [Snark](https://github.com/linusareng/Snark) · [Curto Serif](https://github.com/dqev/curto) · [Shalymenov Block](https://github.com/alexander-shalymenov/shalymenov-block)

```bash
scripts/run_a100.sh a100-cu124-py310-cpu python -m evaluation.ref2font_atlas.evaluate prepare --work-dir /outputs/ref2font
GPU_ID=0 tianyi/models/ref2font_v3/run.sh --requests /outputs/ref2font/requests.jsonl
scripts/run_a100.sh a100-cu124-py310-cpu python -m evaluation.ref2font_atlas.evaluate score --work-dir /outputs/ref2font
```

The scorer thresholds the grayscale glyph masks at 128 and compares them in their fixed row-major cells. It averages IoU over the 71 glyphs and then across the three fonts. The archived mean IoU was **0.09231242159862153**. The score measures glyph shape and placement for these three atlases.

## MetaX C500

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node. The evaluator renders the same fixtures with RAQM, generates the three
atlases on the selected device, and writes `metrics.json` under
`outputs/ref2font_v3/muxic500/`. The archived mean glyph IoU was **0.092566**.

```sh
python3 -m evaluation.ref2font_atlas.evaluate_MUXIC500
```

## Ascend 910B

Run all three fonts. To rescore existing atlases, add `--score-only`.

```bash
python3 -m evaluation.ref2font_atlas.evaluate_ascend910b
```
