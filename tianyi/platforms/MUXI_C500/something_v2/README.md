# SomethingV2 on MetaX C500

SomethingV2 is a Stable Diffusion checkpoint for stylized text-to-image generation. C500 and A100 use the same FP16 text encoder and UNet with FP32 VAE decoding. Both use 512 × 512 resolution, 50 DDIM steps, guidance 7.5, an empty negative prompt, and a seeded CPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned Diffusers weights on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [SomethingV2 weights](https://huggingface.co/NoCrypt/SomethingV2/tree/18bdd0f8bea13cc78d20d605ec423291057f1c1e)

```sh
bash tianyi/platforms/MUXI_C500/something_v2/run.sh \
  --prompt 'an illustration of a cat on a windowsill' --seed 42 --output /outputs/cat.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.72500** on C500 and **0.75000** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model something_v2
```
