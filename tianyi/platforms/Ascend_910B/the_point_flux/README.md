# FLUX The Point LoRA on Ascend 910B

Use [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) with the [LoRA from Hugging Face](https://huggingface.co/alvdansen/the-point-flux) and [A100 settings](../../../models/the_point_flux/config.json).

```bash
bash tianyi/platforms/Ascend_910B/the_point_flux/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/the_point_flux/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model the_point_flux
```
