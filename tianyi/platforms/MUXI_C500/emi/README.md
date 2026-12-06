# Emi on MetaX C500

Emi is AI Picasso's SDXL text-to-image model. C500 uses the same FP16 checkpoint as A100 and generates 512 × 512 images with 50 Euler steps, guidance 7.5, and a CPU random generator. The runner downloads the pinned weights on first use. [Emi weights](https://huggingface.co/aipicasso/emi/tree/ad12ad24db1a7447aa60d54c375a1413a53c7e67)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 setup](../whitebox_cartoonizer/README.md)

Request access to Emi on Hugging Face and set `HF_TOKEN` before the first run.

```sh
bash tianyi/platforms/MUXI_C500/emi/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/emi.png
```

## Evaluation

The 100-prompt GenEval run scored **0.59375** on C500 and **0.600** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model emi
```
