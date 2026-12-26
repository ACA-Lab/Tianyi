# Matrix-Game on MLU590

[Matrix-Game](https://github.com/SkyworkAI/Matrix-Game/tree/51913b2bfa78a6d54de912b8348b1d318f4d36e2/Matrix-Game-1) turns an initial image and keyboard and mouse inputs into a gameplay clip. The runner downloads [Skywork/Matrix-Game](https://huggingface.co/Skywork/Matrix-Game) on first use. The transformer stays on one MLU590. The text encoder and VAE move to the card one layer at a time.

## Inference

Pass a JSON list of jobs. Each job needs an `image`, an `output` MP4 path and `controls` with one row per frame for `keyboard` and `mouse`. The example uses 17 frames. The keyboard columns are forward, back, left, right, jump and attack. Mouse rows hold vertical and horizontal offsets. Paths under `/outputs` refer to the host output directory.

Example inputs · [sample-jobs.json](../../../models/matrix_game/sample-jobs.json) · [road.jpg](../../../models/matrix_game/road.jpg)

```bash
bash tianyi/platforms/MLU_590/matrix_game/run.sh \
  --jobs /workspace/tianyi/models/matrix_game/sample-jobs.json
```

Each clip is 832 × 480 at 16 fps. The sampler uses 30 reverse Euler steps, shift 15, CFG 6 and embedded guidance 4.5. The initial noise uses seed 42 by default. The VAE samples separately, so frames can vary between runs.

## Evaluation

```bash
python3 evaluation/matrix_game_idm/evaluate_MLU590.py --model matrix_game
```

The evaluator downloads the 15 starting images and action labels from GameWorldScore and prepares `jobs.json`. OpenAI's inverse dynamics model scores 180 transitions on CPU. Keyboard and camera precision are saved in `outputs/MLU_590/matrix_game/idm/scores.json`. Add `--score-only` to reuse existing clips.
