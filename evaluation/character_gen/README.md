# CharacterGen geometry evaluation

The evaluation uses LcohTheNerd’s 256-triangle CC0 character. It renders a transparent, orthographic front view for inference and uses the original OBJ as the geometry reference. The archived single-character score is **0.0413263757740102** Chamfer-L1. Training-set overlap is unknown. [OpenGameArt asset](https://opengameart.org/content/low-poly-anime-girl)

```bash
bash scripts/run_a100.sh a100-cu124-charactergen python -m evaluation.character_gen.evaluate \
    --output-dir /outputs/character_gen_eval
```

The evaluator rotates the reference into the prediction’s camera convention, centers both bounding boxes, and normalizes each mesh by its height. It samples 20,000 surface points from each mesh with seed 42, then averages the two directed Euclidean nearest-neighbor distances. It also reports F-scores at 1%, 2.5%, and 5% of body height. Pass `--prediction` to score an existing OBJ.
