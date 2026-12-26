# Anything v3.1 on MetaX C500

Anything v3.1 is a Stable Diffusion checkpoint for anime illustrations. C500 and A100 use the same FP16 text encoder and UNet, with FP32 VAE decoding. Both generate 512 × 512 images using 50 DDIM steps, guidance 7.5, an empty negative prompt, and a seeded CPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned Diffusers weights on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Anything v3.1 weights](https://huggingface.co/Linaqruf/anything-v3-1/tree/907b769ec43b228c9943b4df5ea193d6e885f840)

```sh
bash tianyi/platforms/MUXI_C500/anything_v3_1/run.sh \
  --prompt 'an anime illustration of a student cycling through a city park' --seed 42 --output /outputs/park.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.68750** on C500 and **0.71875** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anything_v3_1
```
