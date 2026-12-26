# Emi on MetaX C500

Emi is an SDXL model for generating illustrations from text. This runner follows
[AI Picasso's Diffusers example](https://huggingface.co/aipicasso/emi/blob/ad12ad24db1a7447aa60d54c375a1413a53c7e67/README.md)
with 20 Euler ancestral steps. It generates 1024 × 1024 images at guidance 5
without a negative prompt. The pipeline loads FP16 weights, decodes with the
VAE in FP32 and applies the SDXL watermark.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md), request access to
[Emi on Hugging Face](https://huggingface.co/aipicasso/emi) and set `HF_TOKEN`.
Run from the repository root. The first run downloads the model.

```sh
bash tianyi/platforms/MUXI_C500/emi/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/emi.png
```

## Evaluation

Run the first 100 GenEval prompts with CPU seeds 42–141. The
[matched A100 instructions](../../../../evaluation/geneval/MUXI_C500.md#emi-on-metax-c500)
use the same 20-step sampler on both platforms.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model emi
```
