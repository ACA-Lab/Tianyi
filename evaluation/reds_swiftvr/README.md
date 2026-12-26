# SwiftVR on REDS validation

The evaluator downloads the sharp and bicubic ×4 validation archives from
the official REDS mirror. It runs all 30 sequences at 24 fps and compares
the first 97 emitted PNGs with the corresponding top-left 1280 × 704
reference regions. RGB PSNR and SSIM are averaged within each sequence and
then across sequences.
[Dataset and license](https://seungjunnah.github.io/Datasets/reds.html)

Run on A100.

```sh
python3 -m evaluation.reds_swiftvr.evaluate
```

On C500, use the shared image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The runner writes frame scores to `frames.jsonl` and sequence
means to `metrics.json`.

```sh
python3 -m evaluation.reds_swiftvr.evaluate_MUXIC500
```
