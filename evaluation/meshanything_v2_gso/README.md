# MeshAnything V2 on Google Scanned Objects

The evaluator downloads [one GSO mesh](https://fuel.gazebosim.org/1.0/GoogleResearch/models/U_By_Kotex_Sleek_Regular_Unscented_Tampons_36_Ct_Box) and uses it as both the input and the reference. This measures simplification fidelity for a single object.

## A100

Follow the [A100 setup](../../tianyi/models/meshanything_v2/README.md) and run from the repository root.

```sh
python3 -m evaluation.meshanything_v2_gso.evaluate
```

## MetaX C500

Build the shared image and select a card as described in the [C500 setup](../../tianyi/platforms/MUXI_C500/meshanything_v2/README.md).

```sh
python3 -m evaluation.meshanything_v2_gso.evaluate_MUXIC500
```

## Scoring

Both commands use seed 42. The scorer applies the input point cloud's normalization to the reference mesh, samples 20,000 points on each surface and averages the nearest-neighbor Euclidean distances in both directions. Lower is better. To rescore existing outputs, pass `--score-only --output-dir DIR` with `generated.obj` and `generated.normalization.json` in that directory.

With the normalization saved by the current inference code, the original meshes scored **0.413482** on A100 and **0.412401** on C500. The archived normalization gave **0.413644** and **0.412563** respectively. Both meshes scored zero F1 at distance 0.01.

Reference mesh © 2020 Google LLC, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
