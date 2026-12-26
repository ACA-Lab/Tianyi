# Diffusion Fashion on MLU590

[Diffusion Fashion](https://huggingface.co/MohamedRashad/diffusion_fashion/tree/ec8815076d476ca606aa1b76219edeb02497d5b8) is a Stable Diffusion checkpoint for fashion images. The launcher downloads the pinned Diffusers files from Hugging Face.

## Inference

The [sampling settings](../../../models/diffusion_fashion/config.json) generate a 512 × 512 image with 50 PNDM steps and guidance 7.5. The text encoder, UNet and VAE run in FP16 on one MLU590.

```bash
bash tianyi/platforms/MLU_590/diffusion_fashion/run.sh \
    --prompt 'a black denim jacket on a mannequin' --seed 42 --output /outputs/diffusion_fashion/sample.png
```

## GenEval

The [100-prompt run](../../../../evaluation/geneval/README.md) uses seeds 42–141. On MLU590, 76 of 80 single-object images and 8 of 20 two-object images passed. The mean category accuracy was **0.67500** on MLU590 and **0.67500** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model diffusion_fashion
```
