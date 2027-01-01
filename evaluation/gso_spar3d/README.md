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

Seed `2264076598151319` controls the initial point cloud and the 32 DDIM
noise draws on all three platforms.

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
