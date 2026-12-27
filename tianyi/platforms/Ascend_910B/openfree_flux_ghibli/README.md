# FLUX ChatGPT Ghibli LoRA on Ascend 910B

The runner downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) and the [Ghibli LoRA](https://huggingface.co/openfree/flux-chatgpt-ghibli-lora). It uses the prompt as written and renders 512 × 512 images in 20 steps.

```bash
bash tianyi/platforms/Ascend_910B/openfree_flux_ghibli/run.sh --prompt 'A train crossing a lake' --output /outputs/train.png
python3 -m evaluation.geneval.evaluate_ascend910b --model openfree_flux_ghibli
```
