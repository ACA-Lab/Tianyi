# SpatialGen novel-view synthesis

The evaluator downloads `scenes.zip` from
[SpatialGen-Testset](https://huggingface.co/datasets/manycore-research/SpatialGen-Testset)
and extracts `scene_00000`. Both platforms use one conditioning image,
15 target cameras, seed 42 and 512 × 512 RGB views.

## A100

```sh
python3 evaluation/spatialgen_nvs/evaluate.py
```

## MetaX C500

[Prepare the rounding tables](../../tianyi/platforms/MUXI_C500/spatialgen_1_0/README.md)
and run from the repository root with the shared C500 image.

```sh
python3 -m evaluation.spatialgen_nvs.evaluate_MUXIC500
```

The scorer removes the two-pixel grid padding and computes PSNR in dB
for each pair of RGB views. `outputs/spatialgen/nvs/metrics.json` contains
the 15 scores and their arithmetic mean. This single-scene result measures
image fidelity. It does not assess 3D geometry.
