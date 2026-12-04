# Stable Point Aware 3D on Google Scanned Objects

The evaluation uses view zero and the registered scan of the GSO TABLEWARE_SET, identified as object 115 in the archived run. It transforms the reference OBJ into rendering coordinates, then samples 20,000 surface points per mesh and applies independent bounding-box normalization and rigid ICP. The archived symmetric Chamfer-L1 was **0.05037026033051787** for this one object. [Dataset and fixture](../gso_tableware/README.md)

```sh
bash scripts/run_a100.sh a100-cu124-spar3d python -m evaluation.gso_spar3d.evaluate
```
