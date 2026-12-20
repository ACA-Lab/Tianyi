# SpatialGen-1.0 on MetaX C500

[SpatialGen](https://github.com/manycore-research/SpatialGen) reconstructs an
indoor scene from a single RGB view and its layout. It estimates scene
coordinates, projects the point cloud into the target cameras and generates
15 new views. Both FP16 passes use eight diffusion steps and guidance 3.5.

## Inference

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) on a host
with AVX-512F, AVX-512DQ and FMA. Set `MUXI_RENDER_DEVICE` to the assigned
render node. The C500 runtime uses A100 rounding tables for diffusion noise
and the CLIP text encoder. Export them once on an A100. You can reuse `a100-trig.npz`
from Pyramid-Flow.

```sh
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.pyramid_flow_sd3.capture_trig
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.spatialgen_1_0.capture
```

Copy `outputs/a100-trig.npz` and `outputs/spatialgen.npz` into `outputs/` on
the MetaX host. Run from the repository root with the shared C500 image.
The first command downloads `scene_00000` from
[SpatialGen-Testset](https://huggingface.co/datasets/manycore-research/SpatialGen-Testset).
Inference downloads the [checkpoint](https://huggingface.co/manycore-research/SpatialGen-1.0)
and saves the point cloud and RGB views under `outputs/spatialgen/i2s/`.

```sh
bash scripts/run_muxic500.sh --cpu -m evaluation.spatialgen_nvs.prepare
tianyi/platforms/MUXI_C500/spatialgen_1_0/run.sh --scene /outputs/dataset/scene_00000 --seed 42
```

## Evaluation

```sh
python3 -m evaluation.spatialgen_nvs.evaluate_MUXIC500
```

The [evaluation](../../../../evaluation/spatialgen_nvs/README.md) reports mean
PSNR over the 15 target views. It measures image quality for this one scene.
