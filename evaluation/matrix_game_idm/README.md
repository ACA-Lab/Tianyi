# Matrix-Game action control

The 15-pair evaluation uses one initial image per case from eight GameWorldScore biome folders and the first 15 available non-attack controls. Each video has 13 frames at 832 × 480. The author-supplied IDM evaluator scores 12 transitions per clip with its paired action labels. [GameWorldScore](https://github.com/SkyworkAI/Matrix-Game/tree/51913b2bfa78a6d54de912b8348b1d318f4d36e2/Matrix-Game-1/GameWorldScore) · [Cases](cases.json)

```bash
scripts/run_a100.sh a100-cu117-eval-cpu \
  python -m evaluation.matrix_game_idm.evaluate --prepare --work-dir /outputs/matrix-game
GPU_ID=0 tianyi/models/matrix_game/run.sh --jobs /outputs/matrix-game/jobs.json
GPU_ID=0 scripts/run_a100.sh a100-cu117-matrix-game-idm \
  python -m evaluation.matrix_game_idm.evaluate --work-dir /outputs/matrix-game
```

The archived 180 transitions scored **0.6361111111111111** keyboard precision and **0.8999999999999998** camera precision. Each score is reported separately. This subset covers 15 of the 2,432 planned GameWorldScore pairs. The archived sampler used seed 42 for every clip. The per-clip sidecars recorded the intended seeds 42–56.
