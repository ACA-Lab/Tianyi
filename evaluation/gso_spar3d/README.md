# Stable Point Aware 3D on Google Scanned Objects

This test uses one object, TABLEWARE_SET (GSO 115). The [data loader](../gso_tableware/data.py)
combines view 0 with its object mask to create an RGBA image. Passing the RGB
rendering alone makes the background opaque and changes the reconstruction.

```sh
bash scripts/run_a100.sh a100-cu124-spar3d python -m evaluation.gso_spar3d.evaluate
```

The scorer transforms the scan into camera coordinates, samples 20,000 points
per mesh with seed 42, normalizes each bounding box and applies rigid ICP.
It writes symmetric Chamfer-L1 to `outputs/gso_spar3d/metrics.json`. Lower is better.

All three evaluators start point diffusion from seed 2264076598151319.
This is the initial device seed recorded in the MLU590 evaluation
`full-1798175567444092131`. It controls the initial point cloud and the 32
DDIM noise draws. The evaluator writes it to `metrics.json` as
`point_noise_seed`. Use the A100 score from the same evaluation batch for
both device comparisons.

## Cambricon MLU590

```sh
python3 evaluation/gso_spar3d/evaluate_MLU590.py --model stable_point_aware_3d
```

## MetaX C500

Follow the [model access instructions](../../tianyi/platforms/MUXI_C500/stable_point_aware_3d/).
Run the same masked view and scan through the C500 evaluator.

```sh
python3 -m evaluation.gso_spar3d.evaluate_MUXIC500
```

The evaluator writes the mesh, point cloud and `metrics.json` under
`outputs/gso_spar3d/`.
