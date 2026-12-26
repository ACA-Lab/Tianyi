# HY3D-Bench mesh refinement

Generate the coarse mesh with the 2,048-token HY3D-Bench baseline from view 000 of the selected test object. UltraShape uses the same RGBA view to refine that mesh. The scorer samples 20,000 surface points with seed 42, centers and scales each cloud to unit bounding-box diagonal, applies rigid ICP, and averages the two directed distances. The output directory contains both meshes and the coarse, refined and improvement scores. [Test object and sampling protocol](../hy3d_test_object/README.md) · [Coarse model](../../tianyi/models/hy3d_bench_2048/README.md)

```sh
python3 evaluation/hy3d_mesh_refinement/evaluate.py --model ultrashape
```

## MetaX C500

Use the `coarse.glb` produced by the A100 command above. Both refiners then receive the same coarse mesh and the same publicly downloaded view. The scorer uses the same watertight reference, point sampling and ICP settings.

```sh
python3 -m evaluation.hy3d_mesh_refinement.evaluate_MUXIC500 --model ultrashape \
  --coarse outputs/ultrashape/hy3d_mesh_refinement/coarse.glb
```
