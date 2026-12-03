# UltraShape

Refine a coarse object mesh using an RGBA view of the same object on one A100. The A100 run used 50 steps, 32,768 latents, normalization scale 0.99, chunk size 8,000, octree resolution 1,024 and diffusion seed 42. The author samples the input mesh surface separately with an unseeded NumPy generator, so repeated inference can produce different meshes. [Author source](https://github.com/PKU-YuanGroup/UltraShape-1.0/tree/5e8dcef05df101ab00ab6cd5fdd0ed0c74fbca66) · [Checkpoint](https://huggingface.co/infinith/UltraShape/tree/5aeb21a7185d39f042d02b2695802f125a6f5159) · [Image encoder](https://huggingface.co/facebook/dinov2-large/tree/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c)

```sh
bash tianyi/models/ultrashape/run.sh --image /outputs/view.png --coarse /outputs/coarse.glb --output /outputs/refined.glb
python3 evaluation/hy3d_mesh_refinement/evaluate.py --model ultrashape
```

On the recorded HY3D-Bench test object, refinement reduced the mean symmetric Chamfer distance from **0.023751254824746187** to **0.023411657885152946**. [Evaluation](../../../evaluation/hy3d_mesh_refinement/README.md)
