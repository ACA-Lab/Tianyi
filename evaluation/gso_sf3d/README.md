# Stable Fast 3D on GSO10

```sh
python3 evaluation/gso_sf3d/evaluate.py --model stable_fast_3d
```

The original A100 run covered the first 10 of 50 planned objects. This evaluation downloads the public IBRNet rendering archive once, takes view 0 for each object and sets alpha to 255 wherever the corresponding depth is positive. The reference meshes come from GoogleResearch on Gazebo Fuel. [IBRNet renderings](https://github.com/googleinterns/IBRNet#e-google-scanned-objects) · [Mesh sources](fixtures.json)

Each mesh contributes 20,000 surface points sampled with seed 42. The scorer centers each point cloud on its bounding box, normalizes by its bounding-box diagonal and fits rigid ICP to the scan in its original object coordinates. The object's Chamfer distance is the average of the two directional mean nearest-neighbor distances. The reported mean for the ten objects was **0.05372195431508113**. The generated GLBs, per-object scores and ICP transforms are written under `outputs/stable_fast_3d/gso_sf3d/`.

## MetaX C500

Follow the [Stable Fast 3D setup](../../tianyi/platforms/MUXI_C500/stable_fast_3d/README.md)
for checkpoint access and device selection. The evaluator uses the same
ten objects, source views and scan coordinates as the A100 run.

```sh
python3 -m evaluation.gso_sf3d.evaluate_MUXIC500 --model stable_fast_3d
```

The mean Chamfer distance was **0.053744** on C500 and **0.053722** on
A100. The C500 evaluator saves the GLBs and `metrics.json` in
`outputs/stable_fast_3d/gso_sf3d_muxic500/` by default.
