# GSO tableware O-Voxel geometry

```sh
python3 evaluation/gso_ovoxel/evaluate.py --model trellis2_4b
```

The input is the IBRNet RGB rendering of Google Scanned Objects `TABLEWARE_SET`, view 0. Its pixels are opaque, so the model sees the whole frame. The reference mesh comes from GoogleResearch on Gazebo Fuel. [Rendering and mesh sources](../gso_tableware/README.md)

The recorded protocol uses every predicted mesh vertex and samples 20,000 reference surface points with seed 42. It centers and scales each point cloud by its bounding-box diagonal, then applies the archived scan-to-render transform to the normalized reference. Rigid ICP aligns the prediction with up to 20 iterations. The score averages nearest-neighbor distances in both directions. The model's training overlap with this object is unknown. The native geometry and metrics are saved in `outputs/trellis2_4b/gso_ovoxel/`.

## MetaX C500

Set `MUXI_RENDER_DEVICE` to the allocated render node. The C500 evaluator
uses the same tableware image, reference mesh, and scoring parameters.

```sh
TIANYI_MUXI_PYTHONPATH=/opt/tianyi/trellis2:/opt/tianyi/trellis2/o-voxel:/opt/tianyi/trellis2/deps \
  bash scripts/run_muxic500.sh -m evaluation.gso_ovoxel.evaluate_MUXIC500 \
  --model trellis2_4b --output-dir /outputs/trellis2_4b/gso_ovoxel_muxic500
```

## MLU590

```sh
python3 evaluation/gso_ovoxel/evaluate_MLU590.py --model trellis2_4b
```

MLU590 uses PyTorch sparse convolution and SDPA. The geometry and scores are saved in `outputs/trellis2_4b/gso-mlu590/`.
