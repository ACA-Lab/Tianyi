# e621 Rising v3 on Ascend 910B

Generate a 512 × 512 image with [e621 Rising v3](https://huggingface.co/hearmeneigh/e621-rising-v3) in 50 steps.

```bash
bash tianyi/platforms/Ascend_910B/e621_rising_v3/run.sh --prompt 'a castle on a hill' --seed 42 --output /outputs/castle.png
python3 -m evaluation.geneval.evaluate_ascend910b --model e621_rising_v3
```
