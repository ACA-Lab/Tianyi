# Pixal3D on Google Scanned Objects

The evaluation uses the first registered GSO object with seed 42. It samples 20,000 surface points per mesh and applies the reference transform, bounding-box normalization and rigid ICP. The archived symmetric Chamfer-L1 was **0.031838023278815936**. Training overlap for this object is unknown. [Dataset and fixture order](../gso_triposr/README.md)

```sh
bash scripts/run_a100.sh a100-cu124-pixal3d python -m evaluation.gso_pixal3d.evaluate
```
