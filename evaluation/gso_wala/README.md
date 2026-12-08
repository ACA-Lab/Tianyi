# WaLa-SV-1B on Google Scanned Objects

Run the five registered view-zero renderings and corresponding scans used by the archived A100 evaluation. Each generation uses seed 42, scale 1.8 and 5 diffusion steps. The score samples 20,000 points per mesh, applies the recorded reference transform, normalizes each point cloud by its bounding box, and aligns it with rigid ICP. The archived mean symmetric Chamfer-L1 was **0.04160839001662192**. [Dataset and evaluation fixtures](../gso_vfusion/README.md)

```sh
bash scripts/run_a100.sh a100-cu124-wala python -m evaluation.gso_wala.evaluate
```

On MetaX C500, build the shared image and set `MUXI_RENDER_DEVICE` to the
allocated render node.

```sh
python3 -m evaluation.gso_wala.evaluate_MUXIC500
```

The C500 release recorded a mean Chamfer-L1 of **0.04155051** on these five
objects. Replaying the C500 archive gave **0.04153775**.
