# Realistic Vision V6.0 B1 noVAE on MetaX C500

Realistic Vision V6.0 B1 is a Stable Diffusion checkpoint for photographic images. C500 and A100 use the same model and external SD VAE FT-MSE in FP16. Both generate 512 × 512 images with 32 DPM-Solver++ steps using Karras sigmas, guidance 7.0, the same negative prompt, and a seeded GPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned model and VAE on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Model weights](https://huggingface.co/SG161222/Realistic_Vision_V6.0_B1_noVAE/tree/9a857a696b9aabbf509073e0aa55ec8200b6ef7d) · [SD VAE FT-MSE](https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/31f26fdeee1355a5c34592e401dd41e45d25a493)

```sh
bash tianyi/platforms/MUXI_C500/realistic_vision_v6_0_b1_novae/run.sh \
  --prompt 'a photograph of a lighthouse on a rocky coast' --seed 42 --output /outputs/lighthouse.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.71250** on C500 and **0.68750** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realistic_vision_v6_0_b1_novae
```
