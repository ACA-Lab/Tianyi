# HY3D-Bench 2048 on MLU590

Tencent's [2,048-token baseline](https://huggingface.co/tencent/HY3D-Bench/tree/01b29de156643f9f84cc4bdc94ff0681f54b5755/token2048)
reconstructs an untextured mesh from one front view. It uses DINOv2-large and
the Hunyuan3D-2.1 VAE from the [A100 configuration](../../../models/hy3d_bench_2048/config.json).
The sampler runs 12 steps with guidance 7.5 and seed 42. Marching cubes extracts
the surface at octree resolution 384.

## Inference

Use the [shared MLU590 image](../../../../dockerfiles/Dockerfile_MLU590).

Example input · [mug.png](../../../models/hy3d_bench_2048/mug.png)

```sh
bash tianyi/platforms/MLU_590/hy3d_bench_2048/run.sh \
  --image /workspace/tianyi/models/hy3d_bench_2048/mug.png --output /outputs/mesh.glb
```

## Evaluation

```sh
python3 evaluation/hy3d_test_object/evaluate_MLU590.py --model hy3d_bench_2048
```

The [single-object test](../../../../evaluation/hy3d_test_object/README.md)
downloads the front view and reference mesh from HY3D-Bench chunk 1263.
It aligns 20,000 points per mesh and writes the symmetric Chamfer distance to
`outputs/hy3d_bench_2048/hy3d-test-object-mlu590/metrics.json`.
