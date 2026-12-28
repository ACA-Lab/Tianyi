# Game Editing on Ascend 910B

Relight the [example scene](../../../models/game_editing/game-buffers/) with
[Game Editing](https://huggingface.co/Brian9999/game-editing) and
[Wan2.1](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B).

```sh
tianyi/platforms/Ascend_910B/game_editing/run.sh \
  --condition /workspace/tianyi/models/game_editing/game-buffers \
  --prompt 'Cold winter light with falling snow' --output /outputs/relit.mp4
python3 -m evaluation.game_editing.evaluate_ascend910b
```

The evaluation generates five G-buffer videos with FFmpeg. The 81-frame result
averaged **0.457783** across ten VBench dimensions (A100 **0.454332**).
