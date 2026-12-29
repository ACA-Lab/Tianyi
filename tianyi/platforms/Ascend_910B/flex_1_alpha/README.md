# Flex.1-alpha on Ascend 910B

The [workflow](../../../models/flex_1_alpha/workflow.json) uses [Flex.1-alpha](https://huggingface.co/ostris/Flex.1-alpha) with its FP8 T5 encoder on CPU. It renders 1024 × 1024 images in 28 Euler steps.

```bash
bash tianyi/platforms/Ascend_910B/flex_1_alpha/run.sh --prompt 'A green clock on a blue wall' --seed 42 --output /outputs/clock.png
```

The first 100 [GenEval](../../../../evaluation/geneval/) prompts scored **0.7875** with seeds 42–141.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model flex_1_alpha
```
