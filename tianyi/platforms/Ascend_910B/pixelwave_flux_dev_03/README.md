# PixelWave FLUX.1-dev 03 on Ascend 910B

The [PixelWave checkpoint](https://huggingface.co/mikeyandfriends/PixelWave_FLUX.1-dev_03) uses 30 DPM++ 2M steps at 1024 × 1024. Accept the [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) terms and sign in to Hugging Face for VAE access.

```bash
bash tianyi/platforms/Ascend_910B/pixelwave_flux_dev_03/run.sh --prompt 'A blue sailboat in a quiet harbor at dusk' --seed 42 --output /outputs/pixelwave_flux_dev_03.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model pixelwave_flux_dev_03
```
