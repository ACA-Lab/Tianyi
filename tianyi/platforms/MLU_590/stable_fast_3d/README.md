# Stable Fast 3D on MLU590

[Stable Fast 3D](https://github.com/Stability-AI/stable-fast-3d) turns one
foreground image into a textured GLB mesh. The network uses BF16 autocast on
MLU and the texture baker uses the original CPU operators.

Build the shared image. Accept the [checkpoint terms](https://huggingface.co/stabilityai/stable-fast-3d)
and set `HF_TOKEN` using an account with access. The runner downloads the pinned
checkpoint and DINOv2 weights.

Example input · [mug.png](../../../models/stable_fast_3d/mug.png)

```bash
docker build -t tianyi:mlu590-comfyui -f dockerfiles/Dockerfile_MLU590 dockerfiles
bash tianyi/platforms/MLU_590/stable_fast_3d/run.sh \
  --image /workspace/tianyi/models/stable_fast_3d/mug.png --output /outputs/mesh.glb
```

```bash
python3 evaluation/gso_sf3d/evaluate_MLU590.py --model stable_fast_3d
```

The evaluation reports mean bidirectional Chamfer distance after rigid ICP
on the ten GSO fixtures used by the A100 run. Meshes and per-object scores
go to `outputs/stable_fast_3d/gso_sf3d`.
