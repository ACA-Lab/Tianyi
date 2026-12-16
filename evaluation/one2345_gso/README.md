# One-2-3-45 GSO evaluation

The archived run used the first three registered objects in the frozen Google Scanned Objects subset. It uses view-zero RGB and registered OBJ references. The scorer samples 20,000 points per mesh, centers and scales each point cloud by its bounding-box diagonal, and applies 20 rigid ICP iterations before computing symmetric Chamfer-L1. The archived mean was **0.0616917548**. [Google Scanned Objects](https://research.google/pubs/google-scanned-objects-a-high-quality-dataset-of-3d-scanned-household-items/)

```bash
bash scripts/run_a100.sh a100-cu124-one2345 python -m evaluation.one2345_gso.evaluate
```

## MetaX C500

The evaluator downloads the [GSO renderings](https://drive.google.com/uc?id=1tKHhH-L1viCvTuBO1xg--B_ioK7JUrrE) and registered meshes listed in the [fixtures](../gso_triposr/fixtures.json).

~~~sh
python3 -m evaluation.one2345_gso.evaluate_MUXIC500
~~~

For each mesh, the evaluator samples 20,000 surface points with seed 42, normalizes the bounding box and runs up to 20 rigid ICP iterations. It writes per-object scores and the mean symmetric Chamfer-L1 distance to `outputs/one2345_gso/metrics.json`. Lower distances indicate closer agreement with the reference meshes.
