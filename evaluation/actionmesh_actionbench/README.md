# ActionMesh ActionBench

```bash
GPU_ID=0 python -m evaluation.actionmesh_actionbench.evaluate
```

The evaluator downloads the frozen ActionBench sample and runs seed 42. Meta's scorer uses 10,000 ICP points and 100,000 Chamfer points. It writes a per-sample CSV and a JSON summary. Use `--score-only` to score the existing meshes in `predictions/`.

The archived 16-frame sample scored **0.0556958517** CD-3D, **0.0942644803** CD-4D and **0.1943230331** CD-Motion. The evaluation uses Meta's [ActionMesh code](https://github.com/facebookresearch/actionmesh/tree/d5c01f5045df55819e337369c9617f603c667e00/actionbench) and [ActionBench dataset](https://huggingface.co/datasets/facebook/actionbench/tree/7a271c2c3840ccd0580d70cf44215ddc65ad3e88).
