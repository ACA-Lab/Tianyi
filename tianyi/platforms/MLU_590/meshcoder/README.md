# MeshCoder on MLU590

MeshCoder turns a point cloud into editable Blender geometry. The model
expects an NPZ with `points` shaped `(1, 16384, 3)`. Accept the published
checkpoint terms and pass `HF_TOKEN` to download its weights.
[Author source](https://github.com/InternRobotics/MeshCoder/tree/2f7b3e45ee515caf6bb152a2fad06a1298612496)
· [Checkpoint](https://huggingface.co/InternRobotics/MeshCoder/tree/f1490abdbce75db6886b88bcfce9fbec250b5596)

Run from the repository root with the shared MLU590 image. Put the point
cloud under `outputs` and generate the script on the MLU. Blender 4.0.2
renders the script in an isolated container using the same image.

```bash
tianyi/platforms/MLU_590/meshcoder/run.sh \
  --points /outputs/points.npz --output /outputs/generated.py
tianyi/platforms/MLU_590/meshcoder/render.sh outputs/generated.py outputs/prediction.ply
```

The table benchmark downloads the same office-table mesh used on A100,
samples 16,384 points and scores the reconstruction with Chamfer-L1.
[Table evaluation](../../../../evaluation/meshcoder_table/README.md)

```bash
python3 evaluation/meshcoder_table/evaluate_MLU590.py --model meshcoder
```
