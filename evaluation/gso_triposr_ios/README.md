# TripoSR-iOS ONNX on Google Scanned Objects

The evaluation uses view zero of the GSO TABLEWARE_SET and its matched reference mesh. It samples 20,000 points per mesh, normalizes their bounding boxes, applies the rendering transform to the normalized reference and runs 20 rigid ICP iterations. The archived Chamfer-L1 for the empirical Python mesh extraction was **0.2357555976614389**. [Dataset and fixture](../gso_tableware/README.md)

```sh
bash scripts/run_a100.sh a100-cu124-triposr-ios python -m evaluation.gso_triposr_ios.evaluate
```

## MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/README.md#setup)
and run from the repository root. The evaluator downloads the GSO render
archive and reference mesh, then runs the [TripoSR-iOS adapter](../../tianyi/platforms/MUXI_C500/triposr_ios/README.md)
on view zero of object `5pYaaCZLC4v`.

```sh
python3 evaluation/gso_triposr_ios/evaluate_MUXIC500.py --model triposr_ios
```

The default output directory is `outputs/triposr_ios/gso_triposr_ios/`.
It contains the reconstruction in `mesh.ply` and the Chamfer-L1 score in
`metrics.json`. Both platforms sample each surface with seed 42.
