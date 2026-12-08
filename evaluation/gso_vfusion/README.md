# VFusion3D GSO5

The evaluator uses view zero of five GSO scans and the original render-world transforms. It draws 20,000 points from each mesh with seed 42, normalizes each point cloud by its bounding-box diagonal and center, then runs rigid ICP for up to 20 iterations. The reported score averages both directions of the Euclidean nearest-neighbor distance and then averages across all five scans. [Fixture list](fixtures.json)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` before starting the
C500 evaluation.

```sh
python3 -m evaluation.gso_vfusion.evaluate_MUXIC500 --model vfusion3d
python3 -m evaluation.gso_vfusion.evaluate_MUXIC500 --model jade_vfusion3d
```

Both checkpoints have identical weights. With the same evaluator, the A100
reference scored 0.033131 and the C500 meshes scored 0.032911 on the five
scans for both checkpoints. Lower Chamfer-L1 is better.
