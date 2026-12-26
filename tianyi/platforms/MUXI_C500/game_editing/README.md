# Game Editing on MetaX C500

[Game Editing](https://huggingface.co/Brian9999/game-editing) uses a text prompt
and five G-buffer videos to change the lighting and weather in a game scene.
The [A100 runner](../../../models/game_editing/README.md) and C500 use the
same BF16 Wan pipeline, CPU seed 0, 50 steps and guidance 5.

## Inference

Build the [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to your render node. Place five aligned 81-frame videos
in `outputs/gbuffers` named `albedo.mp4`, `depth.mp4`, `metallic.mp4`,
`normal.mp4` and `roughness.mp4`. The runner downloads the checkpoint and
[Wan components](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/game_editing/run.sh \
  --condition /outputs/gbuffers --prompt 'Cold winter light with falling snow' \
  --seed 0 --output /outputs/relit.mp4
```

## Evaluation

The [Game Editing evaluation](../../../../evaluation/game_editing/README.md)
creates its own synthetic inputs and scores one 832 × 480 clip with VBench.
C500 scored 0.461750 and A100 scored 0.454332.

```sh
python3 -m evaluation.game_editing.evaluate_MUXIC500
```
