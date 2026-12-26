# Superhero Diffusion on MetaX C500

Superhero Diffusion is a Stable Diffusion fine-tune for comic-book illustrations. C500 and A100 use the same FP16 checkpoint and CLIP assets, 512 × 512 images, 20 PNDM steps, and guidance 7.5. C500 reproduces the A100 Philox initial noise for each seed.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned checkpoint and loader assets on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Superhero Diffusion weights](https://huggingface.co/ogkalu/Superhero-Diffusion/tree/0227306152965e9af9f855cae95bdfb30dc1cbe8)

```sh
bash tianyi/platforms/MUXI_C500/superhero_diffusion/run.sh \
  --prompt 'a comic-book illustration of a superhero above a city skyline' --seed 42 --output /outputs/superhero.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.59375** on both C500 and A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model superhero_diffusion
```
