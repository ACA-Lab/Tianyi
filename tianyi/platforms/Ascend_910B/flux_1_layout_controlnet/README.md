# FLUX.1 Layout ControlNet on Ascend 910B

Save a semantic layout as `outputs/layout.jpg`. The runner downloads the [Layout ControlNet](https://huggingface.co/manycore-research/FLUX.1-Layout-ControlNet). The base model is [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev).

```bash
bash tianyi/platforms/Ascend_910B/flux_1_layout_controlnet/run.sh --layout /outputs/layout.jpg --prompt 'A modern furnished living room.' --output /outputs/room.png
```

Measure PSNR on frame 0 of [SpatialGen](https://huggingface.co/datasets/manycore-research/SpatialGen-Testset) scene 00000.

```bash
python3 -m evaluation.spatialgen_layout.evaluate_ascend910b
```
