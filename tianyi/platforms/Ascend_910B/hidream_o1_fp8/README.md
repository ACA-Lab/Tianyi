# HiDream O1 Image FP8 on Ascend 910B

The [ModelScope weights](https://modelscope.cn/models/drbaph/HiDream-O1-Image-FP8/files?Revision=6a5276e70f621a37e88d8d1a73cf028d2f3afbc4) load in BF16. The [A100 settings](../../../models/hidream_o1_fp8/config.json) generate a 2048 × 2048 image in 50 steps.

```bash
bash tianyi/platforms/Ascend_910B/hidream_o1_fp8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hidream_o1_fp8/bench.png
```

Evaluate the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model hidream_o1_fp8
```
