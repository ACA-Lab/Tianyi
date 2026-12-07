# Illustrious XL v1.0 on MetaX C500

Illustrious XL v1.0 is an SDXL checkpoint for anime illustrations. C500 and A100 load the same FP16 checkpoint and generate 1024 × 1024 images with 30 Euler steps, guidance 7, and a seeded GPU generator. The shared sampling configuration includes the acceptance run's negative prompt.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned checkpoint and SDXL configuration on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Illustrious XL v1.0 weights](https://huggingface.co/Liberata/illustrious-xl-v1.0/tree/9b8fa105b8f6a83f90704e16533debd5026582ec)

```sh
bash tianyi/platforms/MUXI_C500/illustrious_xl_v1_0/run.sh \
  --prompt 'an anime illustration of a flower shop on a rainy street' --seed 42 --output /outputs/flower-shop.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.65000** on C500 and **0.63750** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model illustrious_xl_v1_0
```
