# Z-Image Turbo FP8 AIO on Ascend 910B

The [AIO checkpoint](https://huggingface.co/SeeSee21/Z-Image-Turbo-AIO) includes the text encoder and VAE. The [workflow](../../../models/z_image_turbo_aio/workflow.json) runs 8 steps at 768 × 768, upscales the latent by 1.5× and refines it for 9 steps at 1152 × 1152.

```bash
bash tianyi/platforms/Ascend_910B/z_image_turbo_aio/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The first 100 [GenEval prompts](../../../../evaluation/geneval/) scored **0.95**.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model z_image_turbo_aio
```
