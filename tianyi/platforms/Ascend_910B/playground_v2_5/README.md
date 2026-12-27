# Playground v2.5 on Ascend 910B

The runner downloads [Playground v2.5](https://huggingface.co/playgroundai/playground-v2.5-1024px-aesthetic). The [A100 settings](../../../models/playground_v2_5/config.json) use the native 1024 × 1024 resolution, 50 EDM DPM-Solver++ steps and guidance 3.

```bash
bash tianyi/platforms/Ascend_910B/playground_v2_5/run.sh --prompt 'A greenhouse after rain' --output /outputs/greenhouse.png
python3 -m evaluation.geneval.evaluate_ascend910b --model playground_v2_5
```
