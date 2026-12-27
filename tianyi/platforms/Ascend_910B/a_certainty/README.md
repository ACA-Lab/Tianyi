# A Certainty on Ascend 910B

Generate a 512 × 512 image with [A Certainty](https://huggingface.co/JosephusCheung/ACertainty) in 50 steps.

```bash
bash tianyi/platforms/Ascend_910B/a_certainty/run.sh --prompt 'a castle on a hill' --seed 42 --output /outputs/castle.png
python3 -m evaluation.geneval.evaluate_ascend910b --model a_certainty
```
