# DreamShaper 7 on MLU590

[DreamShaper 7](https://huggingface.co/Lykon/dreamshaper-7/tree/9b481047f77996efa025e75e03941dbf51f506ad) is a Stable Diffusion text-to-image checkpoint. The MLU590 launcher downloads the FP16 text encoder, UNet and VAE from Hugging Face. Their weights match the A100 files after conversion to FP16.

## Inference

The [pipeline](../../../models/dreamshaper_7/config.json) generates a 512 × 512 image with 50 DEIS steps and guidance 7.5. Seed 42 reproduces the initial noise for the first GenEval prompt.

```bash
bash tianyi/platforms/MLU_590/dreamshaper_7/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/dreamshaper_7/bench.png
```

## GenEval

The [100-prompt run](../../../../evaluation/geneval/README.md) uses seeds 42–141. On MLU590, 80 of 80 single-object images and 13 of 20 two-object images passed. The mean category accuracy was **0.82500** on MLU590 and **0.82500** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model dreamshaper_7
```
