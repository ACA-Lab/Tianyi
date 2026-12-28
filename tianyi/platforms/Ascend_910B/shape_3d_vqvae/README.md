# 3DVQVAE on Ascend 910B

Reconstruct a 64³ occupancy grid with the [3DVQVAE checkpoint](https://huggingface.co/yejunliang23/3DVQVAE).

```bash
bash tianyi/platforms/Ascend_910B/shape_3d_vqvae/run.sh \
  --mesh /workspace/tianyi/models/shape_3d_vqvae/cube.obj --output /outputs/reconstruction.npz
```

The evaluator downloads the first five meshes in the [Google Scanned Objects list](../../../../evaluation/gso_sf3d/fixtures.json), checks their SHA256 hashes and reports occupancy IoU and Chamfer distance.

```bash
python3 -m evaluation.gso_voxel.evaluate_ascend910b
```
