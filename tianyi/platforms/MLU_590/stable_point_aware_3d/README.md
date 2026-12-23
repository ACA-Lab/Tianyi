# Stable Point Aware 3D on MLU590

[Stable Point Aware 3D](https://huggingface.co/stabilityai/stable-point-aware-3d) reconstructs a textured mesh from a single image. It samples a point cloud first, then uses those points to estimate the surface and texture. Powered by Stability AI.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/Dockerfile_MLU590) on an x86 host with AVX2 and FMA. Grant your Hugging Face account access to the model and set `HF_TOKEN`. The first run downloads the checkpoint, DINOv2-L and the CLIP weights used by AlphaCLIP.

Place a cutout with an alpha channel at `outputs/input.png`. The model uses BF16 autocast and loads each stage on the MLU as needed. DINOv2 patch projection, position interpolation and texture rasterization run on the CPU.

```sh
bash tianyi/platforms/MLU_590/stable_point_aware_3d/run.sh \
    --image /outputs/input.png --output /outputs/mesh.glb --points /outputs/points.ply
```

## Evaluation

```sh
python3 evaluation/gso_spar3d/evaluate_MLU590.py --model stable_point_aware_3d
```

The [GSO test](../../../../evaluation/gso_spar3d/) uses one view of TABLEWARE_SET and its registered scan. It samples 20,000 points per mesh and reports symmetric Chamfer-L1 after rigid alignment in `outputs/gso_spar3d/metrics.json`. Generation has no fixed seed, so the mesh can vary between runs.
