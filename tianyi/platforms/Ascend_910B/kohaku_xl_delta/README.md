# Kohaku XL Delta on Ascend 910B

Use the [checkpoint](https://huggingface.co/KBlueLeaf/Kohaku-XL-Delta) with the [A100 settings](../../../models/kohaku_xl_delta/config.json).

```bash
bash tianyi/platforms/Ascend_910B/kohaku_xl_delta/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/kohaku_xl_delta/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model kohaku_xl_delta
```
