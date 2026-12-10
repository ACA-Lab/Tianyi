# Game Editing

Example input · [game-buffers](game-buffers/)

```sh
GPU_ID=0 tianyi/models/game_editing/run.sh --condition /workspace/tianyi/models/game_editing/game-buffers \
  --prompt 'Cold winter light with falling snow' --output /outputs/relit.mp4
```

The condition directory contains 81-frame MP4s named `albedo`, `depth`,
`metallic`, `normal` and `roughness`. The Wan sampler generates an 832 × 480
clip with 50 steps and guidance 5 on one A100. Weights are downloaded from
[Game Editing](https://huggingface.co/Brian9999/game-editing) and
[Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B).

```sh
GPU_ID=0 python3 evaluation/game_editing/evaluate.py
```

The evaluation generates the five synthetic G-buffers and scores the resulting
clip with ten VBench custom-input dimensions. The archived macro mean was
**0.454332**. This single-clip proxy measures video quality on synthetic inputs.
