# Furry Diffusion on MLU590

[Furry Diffusion](https://huggingface.co/lunarfish/furrydiffusion/tree/6eea6ada0128435b19920022375336ec42804f0e) is a Stable Diffusion checkpoint for illustrations of anthropomorphic animals. The launcher downloads the pinned Diffusers files from Hugging Face.

## Inference

The [sampling settings](../../../models/furry_diffusion/config.json) generate a 512 × 512 image with 50 PNDM steps and guidance 7.5. The text encoder, UNet and VAE run in FP16 on one MLU590.

```bash
bash tianyi/platforms/MLU_590/furry_diffusion/run.sh \
    --prompt 'a fox in a green coat' --seed 42 --output /outputs/furry_diffusion/sample.png
```

## GenEval

The [100-prompt run](../../../../evaluation/geneval/README.md) uses seeds 42–141. On MLU590, 47 of 80 single-object images and 0 of 20 two-object images passed. The mean category accuracy was **0.29375** on MLU590 and **0.29375** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model furry_diffusion
```
