# AWPortrait XL v1.1 on Ascend 910B

Use the [checkpoint](https://huggingface.co/awplanet/AWPortraitXL) with the [A100 settings](../../../models/awportrait_xl/config.json).

```bash
bash tianyi/platforms/Ascend_910B/awportrait_xl/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/awportrait_xl/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model awportrait_xl
```
