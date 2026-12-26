# FLUX Ghibsky Illustration LoRA on Ascend 910B

Use [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) with the [LoRA from Hugging Face](https://huggingface.co/aleksa-codes/flux-ghibsky-illustration) and [A100 settings](../../../models/flux_ghibsky_illustration/config.json).

```bash
bash tianyi/platforms/Ascend_910B/flux_ghibsky_illustration/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_ghibsky_illustration/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model flux_ghibsky_illustration
```
