# HuMo on COCO person images

This evaluation pairs 15 [COCO val2014](https://cocodataset.org/#download)
images with their [captions and seeds](fixtures.json). Both launchers
download the original JPEGs and generate one 33-frame video per image.
The score averages nine VBench I2V dimensions. COCO has no camera motion
labels, so camera motion is excluded.

## A100

```sh
python3 -m evaluation.humo_coco_person_vbench.evaluate
```

## MetaX C500

Follow the [HuMo setup](../../tianyi/platforms/MUXI_C500/wan21_humo_17b_q4_k_s/README.md)
and run from the repository root. Scoring runs on CPU.

```sh
python3 -m evaluation.humo_coco_person_vbench.evaluate_MUXIC500 \
    --model wan21_humo_17b_q4_k_s
```

Read the nine scores and their mean in
`outputs/wan21_humo_17b_q4_k_s/muxic500/coco-person15/vbench_metrics.json`.

To compare both platforms with the same CPU scorer, reuse the A100 output
directory containing `inputs/`, `videos/` and `annotations.json`.

```sh
python3 -m evaluation.humo_coco_person_vbench.evaluate_MUXIC500 \
    --model wan21_humo_17b_q4_k_s --score-only \
    --output-dir outputs/wan21_humo_17b_q4_k_s/coco-person15
```
