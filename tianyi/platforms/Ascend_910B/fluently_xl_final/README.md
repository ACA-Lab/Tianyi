# Fluently XL Final on Ascend 910B

Use the [checkpoint](https://huggingface.co/fluently/Fluently-XL-Final) with the [A100 settings](../../../models/fluently_xl_final/config.json).

```bash
bash tianyi/platforms/Ascend_910B/fluently_xl_final/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/fluently_xl_final/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model fluently_xl_final
```
