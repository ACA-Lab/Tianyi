# Realistic Vision V3.0 VAE on MetaX C500

Realistic Vision V3.0 VAE is a Stable Diffusion checkpoint for photographic images. C500 and A100 use the same FP16 components, including the bundled VAE, and generate 512 × 512 images with 30 Euler Ancestral steps, guidance 5.0, and a seeded GPU generator. Both use the negative prompt recorded in the shared configuration.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned Diffusers weights on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Realistic Vision V3.0 VAE weights](https://huggingface.co/SG161222/Realistic_Vision_V3.0_VAE/tree/74923bd9d4ca21350afe558823115decd9803685)

```sh
bash tianyi/platforms/MUXI_C500/realistic_vision_v3_0_vae/run.sh \
  --prompt 'a candid photograph of a florist arranging flowers' --seed 42 --output /outputs/florist.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.74375** on both C500 and A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realistic_vision_v3_0_vae
```
