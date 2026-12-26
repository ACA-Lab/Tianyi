# PixArt-XL/2 1024 MS on MetaX C500

[PixArt-XL/2 1024 MS](https://huggingface.co/PixArt-alpha/PixArt-XL-2-1024-MS/tree/b89adadeccd9ead2adcb9fa2825d3fabec48d404)
is a diffusion transformer that generates images from text.

## Inference

Build the [shared C500 image](../README.md#setup) and set
`MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads the
FP16 checkpoint from Hugging Face.

The [pipeline](config.json) cleans captions, uses PixArt's resolution bins
and returns 512 × 512 images. It uses 50 DPM-Solver++ steps, guidance 7.5
and a CPU generator.

```sh
bash tianyi/platforms/MUXI_C500/pixart_xl_2_1024_ms/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/pixart_xl_2_1024_ms/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141 and averages the single-object and two-object scores.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pixart_xl_2_1024_ms
```
