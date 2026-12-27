# FLUX Boris Yeltsin LoRA on Ascend 910B

Use [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) with the [LoRA from Hugging Face](https://huggingface.co/openfree/boris-yeltsin) and [A100 settings](../../../models/openfree_flux_boris_yeltsin/config.json).

```bash
bash tianyi/platforms/Ascend_910B/openfree_flux_boris_yeltsin/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/openfree_flux_boris_yeltsin/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model openfree_flux_boris_yeltsin
```
