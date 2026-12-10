# LucidFusion

Example input · [cube-views](cube-views/)

```sh
tianyi/models/lucidfusion/run.sh --views /workspace/tianyi/models/lucidfusion/cube-views \
  --seed 42 --output /outputs/pointmaps/00.npz
```

Supply four views in `images/` and matching PNG foreground masks in
`masks/`. The coordinate-map model runs on one A100 with the published
LucidFusion UNet, VAE and embeddings.

```sh
python3 evaluation/lucidfusion_gso_pose/evaluate.py
```

The evaluation uses ten objects from IBRNet's public Google Scanned Objects
renders. It derives masks from valid input depth, estimates poses with
crop-adjusted intrinsics, and measures AUC@20 across the 60 relative-pose
pairs. The archived score was **0.2925054814**, with 40 of 40 camera poses
estimated. This evaluation covers the coordinate-map stage and camera pose.
