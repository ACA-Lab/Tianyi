# Google Scanned Objects Voxel Reconstruction

The evaluation downloads the same five meshes for both platforms. It normalizes each mesh, rotates it 90° about the x-axis and subdivides its surface into a 64³ occupancy grid. The scorer reports mean occupancy IoU and symmetric nearest-neighbor distance between voxel centers. [Google Scanned Objects](https://app.gazebosim.org/GoogleResearch/fuel/collections/Google%20Scanned%20Objects)

```sh
python3 -m evaluation.gso_voxel.evaluate
python3 -m evaluation.gso_voxel.evaluate_MUXIC500
```

For C500, set `MUXI_RENDER_DEVICE` before running the evaluator. The default output directory is `outputs/gso_voxel/muxic500`. [C500 inference](../../tianyi/platforms/MUXI_C500/shape_3d_vqvae/README.md)
