# FLUX.1 Krea Dev on Ascend 910B

Use the [checkpoint](https://modelscope.cn/models/black-forest-labs/FLUX.1-Krea-dev) with the [A100 settings](../../../models/flux_1_krea_dev/config.json).

```bash
bash tianyi/platforms/Ascend_910B/flux_1_krea_dev/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_1_krea_dev/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model flux_1_krea_dev
```
