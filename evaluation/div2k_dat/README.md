# DIV2K 4× photo restoration

```sh
python3 evaluation/div2k_dat/evaluate.py --model nomos8k_dat_x4
```

On MetaX C500, set `MUXI_RENDER_DEVICE` and use the same DIV2K benchmark with the C500 inference module.

```sh
python3 -m evaluation.div2k_dat.evaluate_MUXIC500 --model nomos8k_dat_x4
python3 -m evaluation.div2k_dat.evaluate_MUXIC500 --model realwebphoto_dat2_x4
```

All 100 official DIV2K validation photographs contribute one 256 × 256 center crop. Pillow bicubic downsampling makes the 64 × 64 input. The original tests used this synthetic degradation to compare each reconstruction with a known target. DIV2K is available for academic research. [Dataset](https://data.vision.ee.ethz.ch/cvl/DIV2K/)

PSNR uses 8-bit RGB and peak 255. SSIM uses a Gaussian window with sigma 1.5 and population covariance. Each image contributes equally, with no border excluded. The distribution measure uses Clean-FID's CPU Inception features and a cubic kernel, excluding the matching reference and reconstruction from the cross term. Both image sets, per-image scores and the supplementary paired KID are saved under the output directory.
