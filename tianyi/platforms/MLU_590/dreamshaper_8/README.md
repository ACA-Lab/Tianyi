# DreamShaper 8 on MLU590

[DreamShaper 8](https://huggingface.co/Lykon/dreamshaper-8/tree/a7e52b98680b1ba8ff7bce97c7f9f2e2e5337917) is a Stable Diffusion model for text-to-image generation. The launcher downloads the Diffusers checkpoint from Hugging Face and uses its bundled VAE.

## Inference

Run the [FP16 pipeline](../../../models/dreamshaper_8/config.json) at 512 × 512 with the DEIS scheduler, 50 steps and guidance 7.5. The CPU generator supplies the initial noise for both platforms.

```bash
bash tianyi/platforms/MLU_590/dreamshaper_8/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/dreamshaper_8/bench.png
```

## GenEval

The [100-prompt run](../../../../evaluation/geneval/README.md) uses seeds 42–141. On MLU590, 80 of 80 single-object images and 12 of 20 two-object images passed. The mean category accuracy was **0.80000** on MLU590 and **0.77500** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model dreamshaper_8
```
