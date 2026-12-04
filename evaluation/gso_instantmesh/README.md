# InstantMesh on Google Scanned Objects

The archived A100 evaluation uses the first ten GSO view-zero images with verified reference transformations. It keeps the original RGB renders and per-object seeds. Zero123++ generates six views with 8 steps, guidance 4 and trailing Euler ancestral sampling. The mesh stage uses the pinned InstantMesh Large checkpoint. [Dataset and fixture order](../gso_triposr/README.md)

The score samples 10,000 points per surface using seed 417, applies the GSO reference transform and fits trimmed similarity ICP before summing the two directed squared distances. The archived mean was **0.0057411405921107585**.

```sh
bash scripts/run_a100.sh a100-cu124-instantmesh python -m evaluation.gso_instantmesh.evaluate
```
