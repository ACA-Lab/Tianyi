# Animagine XL 4.0 on Ascend 910B

Use the [checkpoint](https://huggingface.co/cagliostrolab/animagine-xl-4.0) with the [A100 settings](../../../models/animagine_xl_4_0/config.json).

```bash
bash tianyi/platforms/Ascend_910B/animagine_xl_4_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/animagine_xl_4_0/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model animagine_xl_4_0
```
