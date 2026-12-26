# FLUX Dev2Pro on Ascend 910B

Use the [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) and [transformer](https://huggingface.co/ashen0209/Flux-Dev2Pro) with the [A100 settings](../../../models/flux_dev2pro/config.json).

```bash
bash tianyi/platforms/Ascend_910B/flux_dev2pro/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_dev2pro/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model flux_dev2pro
```
