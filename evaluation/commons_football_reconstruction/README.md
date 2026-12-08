# Football portrait reconstruction

```sh
python3 evaluation/commons_football_reconstruction/evaluate.py --model flux2_small_decoder
```

The 42 references are 512 × 512 crops of Wikimedia Commons photographs from two July 2026 World Cup matches. Each frozen rectangle comes from a reviewed face detection. The manifest lists the Wikimedia file page, photographer, license, crop rectangle and pixel hash for each downloaded thumbnail. The capture dates come from Wikimedia metadata. [Source records and credits](sources.jsonl)

Each input is encoded and decoded at full resolution using the posterior mode. The evaluator saves the 42 reconstructions and computes RGB PSNR and Gaussian-window SSIM (σ = 1.5, population covariance) on all pixels. The final scores are the arithmetic mean across portraits.

## MetaX C500

The C500 evaluator reuses the same reconstruction and scoring functions. Build the shared image and set `MUXI_RENDER_DEVICE` before running it. [C500 inference](../../tianyi/platforms/MUXI_C500/flux2_small_decoder/README.md)

```sh
python3 -m evaluation.commons_football_reconstruction.evaluate_MUXIC500 --model flux2_small_decoder
```
