# SpatialGen-1.0

Generate a point cloud and 15 target views from the first camera in a [SpatialGen-Testset](https://huggingface.co/datasets/manycore-research/SpatialGen-Testset) scene. The launcher downloads the [weights](https://huggingface.co/manycore-research/SpatialGen-1.0).

```bash
bash tianyi/platforms/Ascend_910B/spatialgen_1_0/run.sh --scene /outputs/dataset/scene_00000
```

Evaluation downloads the scene, runs two 8-step passes with seed 42 and reports mean RGB PSNR at 512 × 512.

```bash
python -m evaluation.spatialgen_nvs.evaluate_ascend910b
```
