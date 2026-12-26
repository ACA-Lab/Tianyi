# MyneFactory Base on MLU590

[MyneFactory Base](https://huggingface.co/MyneFactory/MF-Base/tree/7c28bf720344651fe19a51ead7aba87b1b31bfbb) is a Stable Diffusion checkpoint for generating images from text. The launcher downloads the pinned Diffusers files from Hugging Face.

## Inference

The [sampling settings](../../../models/mf_base/config.json) generate a 512 × 512 image with 50 PNDM steps and guidance 7.5. The text encoder, UNet and VAE run in FP16 on one MLU590.

```bash
bash tianyi/platforms/MLU_590/mf_base/run.sh \
    --prompt 'a riverside town at dusk' --seed 42 --output /outputs/mf_base/sample.png
```

## GenEval

The [100-prompt run](../../../../evaluation/geneval/README.md) uses seeds 42–141. On MLU590, 72 of 80 single-object images and 9 of 20 two-object images passed. The mean category accuracy was **0.67500** on MLU590 and **0.67500** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model mf_base
```
