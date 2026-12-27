# SomethingV2 on Ascend 910B

Generate a 512 × 512 image with [SomethingV2](https://huggingface.co/NoCrypt/SomethingV2) in 50 steps.

```bash
bash tianyi/platforms/Ascend_910B/something_v2/run.sh --prompt 'a castle on a hill' --seed 42 --output /outputs/castle.png
python3 -m evaluation.geneval.evaluate_ascend910b --model something_v2
```
