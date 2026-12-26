# Animagine XL 3.0 on MetaX C500

Animagine XL 3.0 is an SDXL checkpoint for anime-style text-to-image generation. On C500 it uses the same inference code and FP16 checkpoint as A100, with 832 × 1216 images, 28 Euler ancestral steps, and guidance 7. The runner downloads the pinned weights on first use. [Animagine XL 3.0 weights](https://huggingface.co/cagliostrolab/animagine-xl-3.0/tree/d02fc0b0b01a6fbbe9bfca4db176c1f065663b2a)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/animagine_xl_3_0/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/animagine.png
```

## Evaluation

Keep the C500 available for both image generation and GenEval scoring.

The 100-prompt GenEval run scored **0.83125** on C500 and **0.86875** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model animagine_xl_3_0
```
