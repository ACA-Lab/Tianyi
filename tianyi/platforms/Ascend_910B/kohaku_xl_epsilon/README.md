# Kohaku XL Epsilon on Ascend 910B

Use [Kohaku XL Epsilon](https://huggingface.co/KBlueLeaf/Kohaku-XL-Epsilon) with the [A100 settings](../../../models/kohaku_xl_epsilon/config.json).

```bash
bash tianyi/platforms/Ascend_910B/kohaku_xl_epsilon/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/kohaku_xl_epsilon/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model kohaku_xl_epsilon
```
