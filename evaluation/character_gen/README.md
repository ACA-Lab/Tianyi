# CharacterGen geometry evaluation

The evaluation uses LcohTheNerd’s 256-triangle CC0 character. It renders a transparent, orthographic front view for inference and uses the original OBJ as the geometry reference. The archived single-character score is **0.0413263757740102** Chamfer-L1. Training-set overlap is unknown. [OpenGameArt asset](https://opengameart.org/content/low-poly-anime-girl)

```bash
bash scripts/run_a100.sh a100-cu124-charactergen python -m evaluation.character_gen.evaluate \
    --output-dir /outputs/character_gen_eval
```

The evaluator rotates the reference into the prediction’s camera convention, centers both bounding boxes, and normalizes each mesh by its height. It samples 20,000 surface points from each mesh with seed 42, then averages the two directed Euclidean nearest-neighbor distances. It also reports F-scores at 1%, 2.5%, and 5% of body height. Pass `--prediction` to score an existing OBJ.

## MetaX C500

Set `MUXI_RENDER_DEVICE` to the assigned render node and run from the repository
root with the shared C500 image. The evaluator downloads the same OpenGameArt
asset, renders the front view and reconstructs the character with seed 42 and
20 DDIM steps.

```sh
python3 -m evaluation.character_gen.evaluate_MUXIC500 --model character_gen
```

The single-character Chamfer-L1 and F-scores are in
`outputs/character_gen/evaluation/metrics.json`.
