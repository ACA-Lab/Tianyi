# One-2-3-45 GSO evaluation

The archived run used the first three registered objects in the frozen Google Scanned Objects subset. It uses view-zero RGB and registered OBJ references. The scorer samples 20,000 points per mesh, centers and scales each point cloud by its bounding-box diagonal, and applies 20 rigid ICP iterations before computing symmetric Chamfer-L1. The archived mean was **0.0616917548**. [Google Scanned Objects](https://research.google/pubs/google-scanned-objects-a-high-quality-dataset-of-3d-scanned-household-items/)

```bash
bash scripts/run_a100.sh a100-cu124-one2345 python -m evaluation.one2345_gso.evaluate
```
