# Animagine XL 3.1 on Ascend 910B

Use the [checkpoint](https://huggingface.co/cagliostrolab/animagine-xl-3.1) with the [A100 settings](../../../models/animagine_xl_3_1/config.json).

```bash
bash tianyi/platforms/Ascend_910B/animagine_xl_3_1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/animagine_xl_3_1/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model animagine_xl_3_1
```
