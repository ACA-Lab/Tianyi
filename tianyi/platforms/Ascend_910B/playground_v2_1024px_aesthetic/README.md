# Playground v2 1024px Aesthetic on Ascend 910B

The runner downloads [Playground v2 1024px Aesthetic](https://huggingface.co/playgroundai/playground-v2-1024px-aesthetic). The [A100 settings](../../../models/playground_v2_1024px_aesthetic/config.json) use 512 × 512 images, 50 Euler ancestral steps and guidance 7.5.

```bash
bash tianyi/platforms/Ascend_910B/playground_v2_1024px_aesthetic/run.sh --prompt 'A greenhouse after rain' --output /outputs/greenhouse.png
python3 -m evaluation.geneval.evaluate_ascend910b --model playground_v2_1024px_aesthetic
```
