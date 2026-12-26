# Jasper FLUX Upscaler on Ascend 910B

Enlarge an image 4× with [Jasper ControlNet](https://huggingface.co/jasperai/Flux.1-dev-Controlnet-Upscaler). Accept the [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) license and sign in to Hugging Face before running.

```bash
bash tianyi/platforms/Ascend_910B/jasper_flux_upscaler/run.sh --image /workspace/tianyi/models/jasper_flux_upscaler/portrait.jpg --seed 42 --output /outputs/result.png
```

Measure PSNR and SSIM on 96 [Wikimedia Commons portraits](../../../../evaluation/commons_portraits/).

```bash
python3 -m evaluation.commons_portraits.evaluate_ascend910b --model jasper_flux_upscaler
```
