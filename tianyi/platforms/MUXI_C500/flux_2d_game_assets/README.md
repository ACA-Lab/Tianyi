# FLUX 2D Game Assets on MetaX C500

[2D Game Assets](https://huggingface.co/gokaygokay/Flux-2D-Game-Assets-LoRA)
is a FLUX.1-dev LoRA for isolated game objects and pixel art. For a single
image, the author recommends starting the prompt with `GRPZA` and asking
for a white background.

## Inference

Use the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the allocated render node. Run from the
repository root. The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the adapter from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/flux_2d_game_assets/run.sh \
  --prompt 'GRPZA, brass compass, white background, game asset' \
  --seed 42 --output /outputs/flux_2d_game_assets/compass.png
```

The [A100 pipeline](../../../models/flux_2d_game_assets/infer.py) keeps
the adapter separate, runs the transformer and text encoders in FP16 and
decodes in FP32. It uses 50 FlowMatch Euler steps at 512 × 512 with
guidance 7.5.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the 553 original
prompts without the style prefix and CPU seeds 42–594.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_2d_game_assets --full
```

Images and scores go to `outputs/flux_2d_game_assets/geneval553_muxic500/`.
Add `--score-only` to score an existing run.
