# TrinArt Stable Diffusion v2 on MLU590

[TrinArt Stable Diffusion v2](https://huggingface.co/naclbit/trinart_stable_diffusion_v2/tree/c32b10d4fab64b128794856d123675be761193b4) is a Stable Diffusion checkpoint for anime-style illustrations. The launcher downloads the pinned Diffusers files from Hugging Face.

## Inference

The [sampling settings](../../../models/trinart_stable_diffusion_v2/config.json) generate a 512 × 512 image with 50 PNDM steps and guidance 7.5. The text encoder, UNet and VAE run in FP16 on one MLU590.

```bash
bash tianyi/platforms/MLU_590/trinart_stable_diffusion_v2/run.sh \
    --prompt 'a train station on a rainy night' --seed 42 --output /outputs/trinart_stable_diffusion_v2/sample.png
```

## GenEval

The [100-prompt run](../../../../evaluation/geneval/README.md) uses seeds 42–141. On MLU590, 78 of 80 single-object images and 6 of 20 two-object images passed. The mean category accuracy was **0.63750** on MLU590 and **0.61250** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model trinart_stable_diffusion_v2
```
