# Zero-1-to-3 on Google Scanned Objects

Zero-1-to-3 and Stable Zero123 use the same ten objects from the [IBRNet renderings](https://drive.google.com/uc?id=1tKHhH-L1viCvTuBO1xg--B_ioK7JUrrE) on A100, MLU590 and C500. Each object has one source and four target views. For each target, the evaluator reads the relative elevation, azimuth and distance from [fixtures.json](fixtures.json). Each run sets the seed once for all 40 views, using 428 for Zero-1-to-3 and 1933 for Stable Zero123.

## A100

Zero-1-to-3 scored **15.704589238158155 dB** PSNR and **0.6995025038820877** global SSIM.

```sh
bash scripts/run_a100.sh a100-cu124-zero123 python -m evaluation.gso_zero123.evaluate
bash scripts/run_a100.sh a100-cu124-stable-zero123 python -m evaluation.gso_zero123.evaluate --model stable_zero123
```

## MLU590

```sh
python3 -m evaluation.gso_zero123.evaluate_MLU590 --model zero123
python3 -m evaluation.gso_zero123.evaluate_MLU590 --model stable_zero123
```

## MetaX C500

Follow the setup for [Zero-1-to-3](../../tianyi/platforms/MUXI_C500/zero123/README.md)
or [Stable Zero123](../../tianyi/platforms/MUXI_C500/stable_zero123/README.md).

```sh
python3 -m evaluation.gso_zero123.evaluate_MUXIC500 --model zero123
python3 -m evaluation.gso_zero123.evaluate_MUXIC500 --model stable_zero123
```

| Model | PSNR (dB) | Global SSIM | Results |
| --- | ---: | ---: | --- |
| Zero-1-to-3 | 15.708723 | 0.700180 | `outputs/gso_zero123/metrics.json` |
| Stable Zero123 | 13.057660 | 0.545768 | `outputs/gso_stable_zero123/metrics.json` |
