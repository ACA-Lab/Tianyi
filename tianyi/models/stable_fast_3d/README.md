# Stable Fast 3D

Powered by Stability AI. Stable Fast 3D reconstructs a textured mesh from a foreground image. The A100 evaluation used a 512 × 512 RGBA input, BF16 autocast and a 512-pixel texture, then exported the mesh with vertex normals. The Hugging Face checkpoint requires an account with model access. [Community License and attribution](../../../dockerfiles/stable-fast-3d/) · [Checkpoint](https://huggingface.co/stabilityai/stable-fast-3d) · [Author implementation](https://github.com/Stability-AI/stable-fast-3d/tree/ff21fc491b4dc5314bf6734c7c0dabd86b5f5bb2)

Example input · [mug.png](mug.png)

```sh
bash tianyi/models/stable_fast_3d/run.sh --image /workspace/tianyi/models/stable_fast_3d/mug.png --output /outputs/object.glb
```

Run `M001928-SF3D-GSO10-20261122` completed the first 10 of 50 planned GSO objects on one A100. Their mean Chamfer distance was **0.05372195431508113**. [Evaluation](../../../evaluation/gso_sf3d/README.md)

```sh
python3 evaluation/gso_sf3d/evaluate.py --model stable_fast_3d
```
