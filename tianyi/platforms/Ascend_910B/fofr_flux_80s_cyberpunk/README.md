# FLUX 80s Cyberpunk LoRA on Ascend 910B

Use [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) with the [LoRA from Hugging Face](https://huggingface.co/fofr/flux-80s-cyberpunk) and [A100 settings](../../../models/fofr_flux_80s_cyberpunk/config.json).

```bash
bash tianyi/platforms/Ascend_910B/fofr_flux_80s_cyberpunk/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/fofr_flux_80s_cyberpunk/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model fofr_flux_80s_cyberpunk
```
