# DreamShaper XL Lightning on MLU590

[DreamShaper XL Lightning](https://huggingface.co/Lykon/dreamshaper-xl-lightning/tree/561086c22aba3925b1e8803a73857f061635c7c3) is a distilled SDXL checkpoint for few-step image generation. The launcher downloads the pinned Diffusers files from Hugging Face.

## Inference

To reproduce the [A100 evaluation](../../../models/dreamshaper_xl_lightning/config.json), the launcher uses 50 Euler steps and guidance 7.5 at 512 × 512. The denoiser runs in FP16 and the VAE decodes in FP32.

```bash
bash tianyi/platforms/MLU_590/dreamshaper_xl_lightning/run.sh \
    --prompt 'a fishing boat at dawn' --seed 42 --output /outputs/dreamshaper_xl_lightning/sample.png
```

## GenEval

The [100-prompt run](../../../../evaluation/geneval/README.md) uses seeds 42–141. On MLU590, 80 of 80 single-object images and 13 of 20 two-object images passed. The mean category accuracy was **0.82500** on MLU590 and **0.85000** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model dreamshaper_xl_lightning
```
