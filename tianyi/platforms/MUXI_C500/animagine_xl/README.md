# Animagine XL on MetaX C500

[Animagine XL](https://huggingface.co/Linaqruf/animagine-xl/tree/991b729cc4ff8f9678bb60277587814eed9c9e4f) is a Stable
Diffusion XL model for anime illustrations. The first run downloads the
published FP16 weights from Hugging Face.

## Generate an image

Set `MUXI_RENDER_DEVICE` to your assigned render node and run from the
repository root with the [shared C500 image](../whitebox_cartoonizer/README.md).

```sh
bash tianyi/platforms/MUXI_C500/animagine_xl/run.sh \
  --prompt 'masterpiece, best quality, a mountain observatory above the clouds' \
  --negative-prompt 'lowres, text, blurry, watermark' --seed 42 \
  --output /outputs/animagine_xl/observatory.png
```

## Evaluate

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged, an empty negative prompt and CPU seeds 42 through 141. Sampling
uses 50 Euler ancestral steps and guidance 12. SDXL receives an original size of
4096 × 4096 and a target size of 1024 × 1024. The detector runs on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model animagine_xl
```

The C500 run scored **0.84375**. An A100 rerun with the same [author
settings](config.json) scored **0.85000**. For this comparison, use
[this inference module](infer.py) on both platforms. The original A100
entry point defaults to 512 × 512 and guidance 7.5.
