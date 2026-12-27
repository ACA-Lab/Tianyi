# Nunchaku 0.3.1 FLUX.1-dev on Ascend 910B

Use the [INT4 transformer](https://huggingface.co/mit-han-lab/svdq-int4-flux.1-dev) with the text encoders and VAE from [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev).

```bash
bash tianyi/platforms/Ascend_910B/nunchaku_031_flux1_dev/run.sh --prompt 'A photo of a bench' --seed 42 --output /outputs/nunchaku_031_flux1_dev.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model nunchaku_031_flux1_dev
```
