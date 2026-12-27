# FLUX.2-dev Turbo on Ascend 910B

The [Turbo LoRA](https://modelscope.cn/models/fal/FLUX.2-dev-Turbo) runs on [FLUX.2-dev](https://modelscope.cn/models/black-forest-labs/FLUX.2-dev) at 768 × 768 with the eight [published sigmas](../../../models/fal_flux2_dev_turbo/config.json).

```bash
bash tianyi/platforms/Ascend_910B/fal_flux2_dev_turbo/run.sh --prompt 'A sailboat moored beside a pier' --seed 42 --output /outputs/pier.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model fal_flux2_dev_turbo
```
