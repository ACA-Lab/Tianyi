# Hunyuan-GameCraft 1.0 on Ascend 910B

[GameCraft](https://huggingface.co/tencent/Hunyuan-GameCraft-1.0) generates
33 frames at 1216 × 704 and 24 fps. This example turns the camera left.

```sh
tianyi/platforms/Ascend_910B/hunyuan_gamecraft/run.sh \
  --image /workspace/tianyi/models/hunyuan_gamecraft/start.jpg \
  --prompt 'A kitchen interior' --action left --seed 42 --output /outputs/gamecraft.mp4
tianyi/platforms/Ascend_910B/hunyuan_gamecraft/run.sh --evaluate
```

Evaluation downloads 15 [WBench](https://huggingface.co/datasets/meituan-longcat/WBench)
cases and the [MegaSAM weights](https://huggingface.co/meituan-longcat/WBench-weights).
CPU camera tracking takes several minutes per clip. First-turn accuracy was
0.7090 on 910B and 0.7274 on A100.
