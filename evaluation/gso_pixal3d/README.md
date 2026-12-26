# Pixal3D on Google Scanned Objects

The evaluation uses the first registered GSO object with seed 42. It samples 20,000 surface points per mesh and applies the reference transform, bounding-box normalization and rigid ICP. The archived symmetric Chamfer-L1 was **0.031838023278815936**. Training overlap for this object is unknown. [Dataset and fixture order](../gso_triposr/README.md)

```sh
bash scripts/run_a100.sh a100-cu124-pixal3d python -m evaluation.gso_pixal3d.evaluate
```

## MUXI_C500

Run the [C500 adapter](../../tianyi/platforms/MUXI_C500/pixal3d/README.md)
from the repository root.

```sh
bash tianyi/platforms/MUXI_C500/pixal3d/run.sh --evaluate
```

The evaluator uses the same RGB view of `5pYaaCZLC4v`, seed 42 and 20,000
surface samples per mesh as A100. It writes `outputs/gso_pixal3d/metrics.json`.
The score measures geometry on this object alone. It does not assess
texture quality.
