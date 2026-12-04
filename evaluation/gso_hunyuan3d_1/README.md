# Hunyuan3D-1 Standard on Google Scanned Objects

The evaluation uses the first ten GSO objects with verified reference transforms. The archived run used seed 42 plus each object's original fixture position, 50 multiview steps, guidance 2 and a target of 10,000 mesh faces. [Dataset and fixture order](../gso_triposr/README.md)

The scorer samples 20,000 points on both surfaces with seed 42, transforms the reference into rendering coordinates, independently normalizes the bounding boxes and fits rigid ICP. The archived mean symmetric Chamfer-L1 was **0.042263242809988416**.

```sh
bash scripts/run_a100.sh a100-cu124-hunyuan3d1 python -m evaluation.gso_hunyuan3d_1.evaluate
```
