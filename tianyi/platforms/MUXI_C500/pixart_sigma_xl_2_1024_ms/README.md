# PixArt-Sigma XL/2 1024 MS on MetaX C500

[PixArt-Sigma](https://huggingface.co/PixArt-alpha/PixArt-Sigma-XL-2-1024-MS/tree/e102b3591cc82e97071b8b4cb90d834d0c487207)
generates images from text with a diffusion transformer. It selects a native
resolution bin and returns a 512 × 512 image. The [A100 settings](../../../models/pixart_sigma_xl_2_1024_ms/config.json)
use 50 DPM-Solver++ steps, guidance 7.5 and a CPU generator.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads
the pipeline from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/pixart_sigma_xl_2_1024_ms/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The pipeline loads FP16 weights. The patch projection and the first block's
self-attention use CPU accumulation with explicit FP16 rounding. The remaining
transformer blocks run on C500.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts and seeds 42–141. The category mean was **0.81875** on both C500
and A100. The unmodified C500 pipeline scored 0.775.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pixart_sigma_xl_2_1024_ms
```
