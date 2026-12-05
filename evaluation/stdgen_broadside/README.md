# StdGEN on Broadside avatars

```bash
python -m evaluation.stdgen_broadside.evaluate
```

The eight CC0 avatars use seeds 43–50. Blender 4.0.2 produces one transparent front view per avatar and exports its triangulated surface at a standing height of 1.7 m. [Avatar sources and checksums](fixtures.json)

The evaluator reuses the global yaw selected on the separate Virgil development asset. It aligns standing height and bounding-box centers, samples 30,000 points per surface and computes symmetric Chamfer-L1. The archived mean was **0.15352174 m**. This is an external eight-character comparison. Pass `--score-only` to reuse the prepared fixtures and GLBs.
