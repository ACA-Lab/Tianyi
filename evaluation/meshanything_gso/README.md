# MeshAnything on Google Scanned Objects

The benchmark reconstructs one mesh from the [Google Scanned Objects tableware set](https://fuel.gazebosim.org/1.0/GoogleResearch/models/TABLEWARE_SET). It samples 2,048 points, estimates normals with 20 neighbors, and duplicates the samples to fill the 4,096-point input. The scorer independently centers and RMS-normalizes the two meshes, then computes symmetric mean squared nearest-neighbor vertex distance. Both platforms use seed 42.

On A100:

```sh
python3 -m evaluation.meshanything_gso.evaluate
```

On MetaX C500, build the [shared image](../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
python3 -m evaluation.meshanything_gso.evaluate_MUXIC500
```

Pass `--score-only` to score an existing `generated.obj` in the output directory.

Reference mesh © 2020 Google LLC, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
