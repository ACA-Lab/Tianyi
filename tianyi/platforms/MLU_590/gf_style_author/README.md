# Gf_style on MLU590

[Gf_style](https://huggingface.co/xiaolxl/Gf_style/tree/328901ae1e717765bf944e547841e49931f71afc) is a Stable Diffusion model for Chinese costume
illustrations. This preset follows the DDIM and latent upscaling settings in
the author's [e1 example](https://huggingface.co/xiaolxl/Gf_style/blob/328901ae1e717765bf944e547841e49931f71afc/examples/e1.png).
Use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).

## Inference

The first run downloads Gf_style, the SD 1.5 configuration and the external
[MSE VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/31f26fdeee1355a5c34592e401dd41e45d25a493).
The [shared preset](../../../models/gf_style_author/config.json) uses 30 DDIM steps, guidance 7 and the
penultimate CLIP layer. It doubles a 504 × 320 latent image with bilinear
interpolation and refines it at strength 0.7 to produce a 1008 × 640 image.

```sh
bash tianyi/platforms/MLU_590/gf_style_author/run.sh \
  --prompt 'a scholar beside a lotus pond' --seed 42 --output /outputs/scholar.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores the first 100 prompts.
Both platforms prepend the author's quality tags, use the same negative
prompt and draw noise on CPU with seeds 42–141.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model gf_style_author
```
