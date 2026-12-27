# LGM on Ascend 910B

LGM downloads the [FP16 checkpoint](https://huggingface.co/ashawkey/LGM) and reconstructs a Gaussian PLY from four views and their camera poses.

```bash
base=/workspace/tianyi/models/lgm
bash tianyi/platforms/Ascend_910B/lgm/run.sh \
    --images "$base"/cube-view-{0..3}.png \
    --poses "$base"/cube-camera-{0..3}.txt \
    --output /outputs/lgm.ply
```

[GSO evaluation](../../../../evaluation/gso_lgm/) uses a [research-only rasterizer](../../../../dockerfiles/ascend910b/LGM_RASTER_LICENSE.md).
