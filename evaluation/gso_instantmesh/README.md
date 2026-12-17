# InstantMesh on Google Scanned Objects

The archived A100 evaluation uses the first ten GSO view-zero images with verified reference transformations. It keeps the original RGB renders and per-object seeds. Zero123++ generates six views with 8 steps, guidance 4 and trailing Euler ancestral sampling. The mesh stage uses the pinned InstantMesh Large checkpoint. [Dataset and fixture order](../gso_triposr/README.md)

The score samples 10,000 points per surface using seed 417, applies the GSO reference transform and fits trimmed similarity ICP before summing the two directed squared distances. The archived mean was **0.0057411405921107585**.

```sh
bash scripts/run_a100.sh a100-cu124-instantmesh python -m evaluation.gso_instantmesh.evaluate
```

## MetaX C500

Follow the [InstantMesh setup](../../tianyi/platforms/MUXI_C500/instantmesh/README.md#inference)
and keep `TIANYI_ASSET_DIR` set. The evaluator downloads the same ten
registered GSO inputs and reference meshes as the A100 run. It generates
six views per object on C500 and runs FP32 reconstruction and scoring on CPU.

```sh
python3 -m evaluation.gso_instantmesh.evaluate_MUXIC500 --model instantmesh
```

The mean squared Chamfer distance was **0.00559991** on C500 and **0.00574114**
on A100. The per-object scores are in `outputs/instantmesh/gso_instantmesh/metrics.json`.
