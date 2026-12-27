# 3DVQVAE on Ascend 910B

Reconstruct a 64³ occupancy grid with the [3DVQVAE checkpoint](https://huggingface.co/yejunliang23/3DVQVAE).

```bash
bash tianyi/platforms/Ascend_910B/shape_3d_vqvae/run.sh \
  --mesh /workspace/tianyi/models/shape_3d_vqvae/cube.obj --output /outputs/reconstruction.npz
```

Measure occupancy IoU and Chamfer distance on five meshes from [Google Scanned Objects](https://app.gazebosim.org/GoogleResearch/fuel/collections/Google%20Scanned%20Objects).

```bash
python3 -m evaluation.gso_voxel.evaluate_ascend910b
```
