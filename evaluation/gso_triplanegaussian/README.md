# TriplaneGaussian on Google Scanned Objects

The evaluation uses the first ten GSO objects with verified transforms and seed 42 plus each object's original fixture position. Point-E extracts the mesh on a 128³ grid. The scorer samples 10,000 points per surface with seed 417, applies the reference transform and computes symmetric squared Chamfer after trimmed similarity ICP. The archived mean was **0.01128846102255766**. [Dataset and fixture order](../gso_triposr/README.md)

```sh
bash scripts/run_a100.sh a100-cu124-triplanegaussian python -m evaluation.gso_triplanegaussian.evaluate
```
