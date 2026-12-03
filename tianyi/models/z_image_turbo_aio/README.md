# Z-Image Turbo FP8 AIO

The [FP8 AIO checkpoint](https://huggingface.co/SeeSee21/Z-Image-Turbo-AIO) includes the text encoder and VAE. The archived workflow samples at 768×768 for eight steps, upscales the latent to 1152×1152, and refines it for nine steps with denoise 0.55.

```bash
bash tianyi/models/z_image_turbo_aio/run.sh --prompt "a photo of a bench" --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate --model z_image_turbo_aio
```

In the archived [GenEval100](../../../evaluation/geneval/) run, the detector marked 79/80 single-object images and 18/20 two-object images correct. Mean category accuracy was **0.94375**.
