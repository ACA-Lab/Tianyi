# DreamMat GSO30 evaluation

```bash
GPU_ID=0 scripts/run_a100.sh a100-cu124-dreammat \
    python -m evaluation.gso_dreammat.evaluate --work-dir outputs/dreammat
```

The evaluator downloads the registered GSO meshes and gallery, renders the geometry and lighting controls with Blender 3.1.2, and generates one image per object. The archived A100 run split the 30 objects across three cards. This launcher runs the same samples in order on one card.

DINOv2 ranks the 30 object IDs by their best match across four gallery views each. The archived identity Top-1 was 0.5 (15/30) and MRR was 0.6627777777777778. Training overlap is unknown, so the result is exploratory. Pass `--score-only` to score the 30 existing outputs and write `metrics.json`.
