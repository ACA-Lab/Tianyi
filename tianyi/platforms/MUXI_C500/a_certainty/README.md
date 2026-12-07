# A Certainty on MetaX C500

A Certainty is a Stable Diffusion model for anime-style image generation. The C500 launcher reuses the A100 pipeline with FP16 denoising and FP32 VAE decoding. Both platforms generate 512 × 512 images with 50 DDIM steps, guidance 7.5, and a seeded CPU generator. [Published model](https://huggingface.co/JosephusCheung/ACertainty/tree/43955a542fa0c6a2c7265e62684e9949917433f7)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned model from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/a_certainty/run.sh \
  --prompt 'an anime illustration of a riverside village' --seed 42 --output /outputs/village.png
```

## Evaluation

The C500 and A100 acceptance runs both scored **0.69375** on the same 100 GenEval prompts. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model a_certainty
```
