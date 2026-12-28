# FLUX Paul Cézanne LoRA on Ascend 910B

The runner downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) and the [Paul Cézanne LoRA](https://huggingface.co/openfree/paul-cezanne). It uses the prompt as written and generates a 512 × 512 image in 20 steps.

```bash
bash tianyi/platforms/Ascend_910B/openfree_flux_paul_cezanne/run.sh --prompt 'Apples on a linen tablecloth' --seed 42 --output /outputs/apples.png
python3 -m evaluation.geneval.evaluate_ascend910b --model openfree_flux_paul_cezanne
```
