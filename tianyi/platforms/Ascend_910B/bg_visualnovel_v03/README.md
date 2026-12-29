# BG Visual Novel v0.3 on Ascend 910B

Generate a 512 × 512 image with [BG Visual Novel v0.3](https://huggingface.co/vinesmsuic/bg-visualnovel-v03/tree/4fe98d1d8d6b0b518fe40023e1c5c06e171edaa6). The runner downloads the checkpoint and uses the [A100 sampling settings](../../../models/bg_visualnovel_v03/config.json).

```bash
bash tianyi/platforms/Ascend_910B/bg_visualnovel_v03/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bg_visualnovel_v03/bench.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model bg_visualnovel_v03
```
