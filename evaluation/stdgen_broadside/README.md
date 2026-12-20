# StdGEN on Broadside avatars

```bash
python -m evaluation.stdgen_broadside.evaluate
```

The eight CC0 avatars use seeds 43–50. Blender 4.0.2 produces one transparent front view per avatar and exports its triangulated surface at a standing height of 1.7 m. [Avatar sources and checksums](fixtures.json)

The evaluator reuses the global yaw selected on the separate Virgil development asset. It aligns standing height and bounding-box centers, samples 30,000 points per surface and computes symmetric Chamfer-L1. The archived mean was **0.15352174 m**. This is an external eight-character comparison. Pass `--score-only` to reuse the prepared fixtures and GLBs.

## MetaX C500

Follow the [StdGEN setup](../../tianyi/platforms/MUXI_C500/stdgen/README.md#inference).
The evaluator downloads the eight [Broadside avatars](fixtures.json), renders
the same front views with Blender 4.0.2 and generates one mesh per avatar.
The CPU scorer samples 30,000 points per surface using the same alignment
as the A100 run.

```sh
python3 -m evaluation.stdgen_broadside.evaluate_MUXIC500
```

Use `--score-only` to recompute `outputs/stdgen_broadside/muxic500/metrics.json`
from the existing meshes and reference surfaces.
