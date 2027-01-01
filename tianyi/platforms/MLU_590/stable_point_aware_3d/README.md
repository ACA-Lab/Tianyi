# Stable Point Aware 3D on MLU590

[Stable Point Aware 3D](https://huggingface.co/stabilityai/stable-point-aware-3d) reconstructs a textured mesh from a single image. It samples a point cloud first, then uses those points to estimate the surface and texture. Powered by Stability AI.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/Dockerfile_MLU590) on an x86 host with AVX2 and FMA. Grant your Hugging Face account access to the model and set `HF_TOKEN`. The first run downloads the checkpoint, DINOv2-L and the CLIP weights used by AlphaCLIP.

The model uses BF16 autocast and loads each stage on the MLU as needed. DINOv2 projects patches on the MLU. Position interpolation and texture rasterization run on the CPU.

For point diffusion, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host. The table is shared across models.

Example input · [mug.png](../../../models/stable_point_aware_3d/mug.png)

```sh
bash tianyi/platforms/MLU_590/stable_point_aware_3d/run.sh \
  --image /workspace/tianyi/models/stable_point_aware_3d/mug.png \
  --output /outputs/mesh.glb \
  --points /outputs/points.ply
```

## Evaluation

```sh
python3 evaluation/gso_spar3d/evaluate_MLU590.py --model stable_point_aware_3d
```

The [GSO test](../../../../evaluation/gso_spar3d/) uses one view of TABLEWARE_SET and its registered scan. It samples 20,000 points per mesh with seed 42 and reports symmetric Chamfer-L1 after rigid alignment in `outputs/gso_spar3d/metrics.json`. The evaluator sets the point diffusion seed to 2264076598151319 before loading the model. Standalone inference uses the device’s random seed.
