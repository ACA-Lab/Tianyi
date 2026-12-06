# AnyLORA on MetaX C500

AnyLORA is a Stable Diffusion 1.5 checkpoint for illustration and general text-to-image generation. C500 shares the A100 checkpoint and sampling code, using FP16 throughout, 512 × 512 output, 50 PNDM steps, guidance 7.5, and CPU-seeded noise. [Published checkpoint](https://huggingface.co/emilianJR/AnyLORA/tree/dde42eab4b5243372460fe0724cec36a7ee220eb)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned weights from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/anylora/run.sh \
  --prompt 'an illustration of a mountain village in spring' \
  --seed 42 --output /outputs/village.png
```

## Evaluation

With the A100 call settings and the same GenEval scorer, the mean category accuracy over 100 prompts was **0.76875** on C500 and **0.74375** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anylora
```
