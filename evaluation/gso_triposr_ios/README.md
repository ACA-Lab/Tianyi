# TripoSR-iOS ONNX on Google Scanned Objects

The evaluation uses view zero of the GSO TABLEWARE_SET and its matched reference mesh. It samples 20,000 points per mesh, normalizes their bounding boxes, applies the rendering transform to the normalized reference and runs 20 rigid ICP iterations. The archived Chamfer-L1 for the empirical Python mesh extraction was **0.2357555976614389**. [Dataset and fixture](../gso_tableware/README.md)

```sh
bash scripts/run_a100.sh a100-cu124-triposr-ios python -m evaluation.gso_triposr_ios.evaluate
```

For MetaX C500, set `MUXI_RENDER_DEVICE` to the allocated render node and run:

```sh
python3 evaluation/gso_triposr_ios/evaluate_MUXIC500.py --model triposr_ios
```
