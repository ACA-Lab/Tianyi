# FLUX President Yoon LoRA on Ascend 910B

The runner downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) and the [President Yoon LoRA](https://huggingface.co/openfree/korea-president-yoon). It generates a 512 × 512 image in 20 steps with guidance 3.5.

```bash
bash tianyi/platforms/Ascend_910B/openfree_flux_president_yoon/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate_ascend910b --model openfree_flux_president_yoon
```
