# ActionMesh ActionBench

```bash
GPU_ID=0 python -m evaluation.actionmesh_actionbench.evaluate
```

The evaluator downloads the frozen ActionBench sample and runs seed 42. Meta's scorer uses 10,000 ICP points and 100,000 Chamfer points. It writes a per-sample CSV and a JSON summary. Use `--score-only` to score the existing meshes in `predictions/`.

The archived 16-frame sample scored **0.0556958517** CD-3D, **0.0942644803** CD-4D and **0.1943230331** CD-Motion. The evaluation uses Meta's [ActionMesh code](https://github.com/facebookresearch/actionmesh/tree/d5c01f5045df55819e337369c9617f603c667e00/actionbench) and [ActionBench dataset](https://huggingface.co/datasets/facebook/actionbench/tree/7a271c2c3840ccd0580d70cf44215ddc65ad3e88).

## MetaX C500

Follow the [ActionMesh setup](../../tianyi/platforms/MUXI_C500/actionmesh/README.md)
and run this command from the repository root.

```sh
python3 -m evaluation.actionmesh_actionbench.evaluate_MUXIC500
```

The evaluator downloads the same 16 frames and reference surfaces from
ActionBench. It runs generation on C500 and alignment and scoring on CPU,
using seed 42, 10,000 ICP points and 100,000 Chamfer points. Add
`--score-only` to reuse the meshes in `outputs/actionmesh/actionbench_c500/predictions/`.

| Platform | CD-3D | CD-4D | CD-Motion |
| --- | ---: | ---: | ---: |
| A100 | 0.055696 | 0.094264 | 0.194323 |
| C500 | 0.056083 | 0.094406 | 0.195726 |

These scores cover one sequence out of 128 in ActionBench.
