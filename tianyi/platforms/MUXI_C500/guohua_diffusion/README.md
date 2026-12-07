# Guohua Diffusion on MetaX C500

Guohua Diffusion is a Stable Diffusion checkpoint for Chinese ink and wash paintings. C500 and A100 use the same FP16 components and generate 512 × 512 images using 50 PNDM steps, guidance 7.5, and a seeded CPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned Diffusers weights on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Guohua Diffusion weights](https://huggingface.co/Langboat/Guohua-Diffusion/tree/5f27a521c8d55bdcc9066d45475f2f703c5d3d78)

```sh
bash tianyi/platforms/MUXI_C500/guohua_diffusion/run.sh \
  --prompt 'a Chinese ink painting of a boat on a misty river' --seed 42 --output /outputs/river.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.66250** on C500 and **0.63750** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model guohua_diffusion
```
