# ToonComposer showcase

The three scenes come from the [ToonComposer authors' 2025 release](https://github.com/TencentARC/ToonComposer/tree/53dc3df95eca4f6a2e3e4c9dea0160a339b12f1c/samples). They supply both the colored first frame and timed sketches the task requires. The A100 run uses 33 frames per clip at 832 × 480, with the first two scenes' sketch indices scaled from their original 61-frame timelines. These showcase scores cover three scenes and six sketch keyframes. PKBench is a separate benchmark.

```bash
scripts/run_a100.sh a100-cu124-py310-cpu python evaluation/tooncomposer_showcase/evaluate.py prepare --work-dir /outputs/tooncomposer
GPU_ID=0 tianyi/models/tooncomposer/run.sh --requests /outputs/tooncomposer/requests.json
scripts/run_a100.sh a100-cu124-py310-cpu python evaluation/tooncomposer_showcase/evaluate.py score --work-dir /outputs/tooncomposer
```

The scorer compares generated edges with each processed sketch within three pixels, averaging F1 within each scene and then across scenes. It also measures how closely the generated first frame matches the processed source. The archived run scored **0.4586264851182998** sketch edge F1, **39.864418135213455 dB** RGB PSNR, and **0.9992171** global luminance SSIM.

## MetaX C500

Select one card as described in the [C500 setup](../../tianyi/platforms/MUXI_C500/README.md#setup).
The evaluator downloads the three scenes from the authors' repository and
runs [ToonComposer](../../tianyi/platforms/MUXI_C500/tooncomposer/README.md)
with seeds 42–44. Each clip has 33 frames at 832 × 480.

```bash
python3 evaluation/tooncomposer_showcase/evaluate_MUXIC500.py
```

The scorer reads the lossless PNGs and writes the per-frame scores and
scene averages to `outputs/tooncomposer/metrics.json`. Each scene contributes
equally to `macro_mean_sketch_edge_f1`.
