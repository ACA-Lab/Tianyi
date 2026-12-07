# Realistic Vision V5.0 on MetaX C500

Realistic Vision V5.0 is a Stable Diffusion checkpoint for photographic images. C500 and A100 use the same FP16 checkpoint and the external SD VAE FT-MSE from acceptance. Both generate 512 × 512 images with 30 Euler Ancestral steps, guidance 5.0, the same negative prompt, and a seeded GPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads both pinned weights on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Realistic Vision V5.0 weights](https://huggingface.co/SG161222/Realistic_Vision_V5.0_noVAE/tree/1cc441aa09ff39008d47357101a3d4bea46c9d2e) · [SD VAE FT-MSE](https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/31f26fdeee1355a5c34592e401dd41e45d25a493)

```sh
bash tianyi/platforms/MUXI_C500/realistic_vision_v5_0_novae/run.sh \
  --prompt 'a photograph of ripe peaches on a kitchen table' --seed 42 --output /outputs/peaches.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.76875** on both C500 and A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realistic_vision_v5_0_novae
```
