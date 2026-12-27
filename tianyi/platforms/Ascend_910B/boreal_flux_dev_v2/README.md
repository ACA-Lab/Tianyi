# Boreal FLUX Dev v2 on Ascend 910B

The runner downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) and the [Boreal v2 LoRA](https://huggingface.co/kudzueye/boreal-flux-dev-v2) for 1024 × 1024 images.

```bash
bash tianyi/platforms/Ascend_910B/boreal_flux_dev_v2/run.sh --prompt 'A snow-covered forest under the northern lights' --seed 42 --output /outputs/boreal_flux_dev_v2.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model boreal_flux_dev_v2
```
