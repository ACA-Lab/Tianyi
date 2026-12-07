# Gf_style on MetaX C500

Gf_style is a Stable Diffusion checkpoint for text-to-image illustration. C500 and A100 use the same FP16 text encoder and denoiser with the original FP32 SD VAE FT-MSE decode. Both generate 512 × 512 images with 50 DDIM steps, guidance 7.5, an empty negative prompt, and a seeded CPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned model and its dependencies on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Model weights](https://huggingface.co/xiaolxl/Gf_style/tree/328901ae1e717765bf944e547841e49931f71afc) · [SD VAE FT-MSE](https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/31f26fdeee1355a5c34592e401dd41e45d25a493)

```sh
bash tianyi/platforms/MUXI_C500/gf_style/run.sh \
  --prompt 'an illustration of a garden at dusk' --seed 42 --output /outputs/garden.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.70625** on C500 and A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model gf_style
```
