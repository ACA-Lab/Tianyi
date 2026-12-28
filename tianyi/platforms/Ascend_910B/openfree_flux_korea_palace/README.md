# FLUX Korea Palace LoRA on Ascend 910B

The runner downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) and the [Korea Palace LoRA](https://huggingface.co/openfree/flux-lora-korea-palace). It uses the prompt as written and generates a 1024 × 1024 image in 50 steps.

```bash
bash tianyi/platforms/Ascend_910B/openfree_flux_korea_palace/run.sh --prompt 'A Korean palace in winter' --output /outputs/palace.png
python3 -m evaluation.geneval.evaluate_ascend910b --model openfree_flux_korea_palace
```
