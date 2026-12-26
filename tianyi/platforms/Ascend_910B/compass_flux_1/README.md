# CoMPaSS FLUX.1 on Ascend 910B

Use [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) with the [LoRA from Hugging Face](https://huggingface.co/blurgy/CoMPaSS-FLUX.1) and [A100 settings](../../../models/compass_flux_1/config.json).

```bash
bash tianyi/platforms/Ascend_910B/compass_flux_1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/compass_flux_1/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model compass_flux_1
```
