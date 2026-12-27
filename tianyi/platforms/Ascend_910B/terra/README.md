# Terra v2 on Ascend 910B

The first run downloads [Terra v2](https://huggingface.co/turing-motors/Terra) and the [starting frames and trajectories](https://huggingface.co/turing-motors/Terra/tree/main/assets). The example continues three frames into a seven-frame clip at 10 fps.

```bash
bash tianyi/platforms/Ascend_910B/terra/run.sh \
  --command curving_to_left/curving_to_left_moderate --output /outputs/terra.mp4
```

Score adjacent frames across the 15 continuation cases.

```bash
python3 -m evaluation.terra_continuation.evaluate_ascend910b
```
