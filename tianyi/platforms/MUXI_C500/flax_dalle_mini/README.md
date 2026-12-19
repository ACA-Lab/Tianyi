# Flax Community DALL·E Mini on MetaX C500

This August 2021 release generates a 256 × 256 image from a text prompt. C500 loads the same [BART weights](https://huggingface.co/flax-community/dalle-mini/tree/dd70b87b3a1cd945142036e7b9a50093796e7299) and [VQGAN weights](https://huggingface.co/flax-community/vqgan_f16_16384/tree/38503412bfd13702a4a96b986366a86a62eb322d) as A100. BART runs in FP16 and samples 256 image tokens. Each step excludes repeated trigrams before selecting the top 50 candidates. VQGAN decodes the tokens in FP32.

## Inference

[Build the shared image and select a C500](../README.md#setup). The first run downloads both checkpoints from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/flax_dalle_mini/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Run the [GenEval benchmark](../../../../evaluation/geneval/README.md) on the first 100 prompts with seeds 42–141. The overall score was **0.20000** on C500 and **0.19375** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flax_dalle_mini
```
