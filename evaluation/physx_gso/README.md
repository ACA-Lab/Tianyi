# PhysX geometry on Google Scanned Objects

The evaluation uses the FIRE_ENGINE fixture. The reference is reconstructed from five public IBRNet depth views. The metric samples 20,000 surface points from the prediction, normalizes both bounding boxes, searches 24 orientations and fits rigid ICP. PhysX-Anything's archived symmetric Chamfer-L1 was **0.05924347098188917**. The archived object description identified it as an armchair. [GSO reference preparation](../gso_geometry/)

```sh
bash scripts/run_a100.sh a100-cu124-physx-anything python -m evaluation.physx_gso.evaluate --model physx_anything
```
