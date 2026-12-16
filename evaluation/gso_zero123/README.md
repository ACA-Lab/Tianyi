# Zero-1-to-3 on Google Scanned Objects

The evaluation downloads the public IBRNet renderings and uses ten objects with one source and four target views each. The archived nominal-angle diagnostic yielded **14.867199337461335 dB** PSNR and **0.6329579438435422** global SSIM. With the published per-view relative cameras, the archived scores were **15.704589238158155 dB** and **0.6995025038820877**. [Frozen view list](fixtures.json)

```sh
bash scripts/run_a100.sh a100-cu124-zero123 python -m evaluation.gso_zero123.evaluate
bash scripts/run_a100.sh a100-cu124-zero123 python -m evaluation.gso_zero123.evaluate --calibrated --output-dir /outputs/gso_zero123_calibrated
```

## Zero-1-to-3 on MetaX C500

Use the [C500 launcher setup](../../tianyi/platforms/MUXI_C500/zero123/README.md).
The evaluator downloads the [IBRNet GSO renderings](https://drive.google.com/uc?id=1tKHhH-L1viCvTuBO1xg--B_ioK7JUrrE)
and reads each relative camera from [fixtures.json](fixtures.json), matching
the A100 `--calibrated` run. It sets seed 428 once for all 40 views.

```sh
python3 -m evaluation.gso_zero123.evaluate_MUXIC500
```

The mean PSNR was **15.708723 dB** and global SSIM was **0.700180**.
The per-view scores and both means are in `outputs/gso_zero123/metrics.json`.

## Stable Zero123 on MetaX C500

Follow the [Stable Zero123 setup](../../tianyi/platforms/MUXI_C500/stable_zero123/README.md).
The evaluator uses the same 40 calibrated GSO views as the A100
`--model stable_zero123 --calibrated` run. It sets seed 1933 once
before generating the first view.

```sh
python3 -m evaluation.gso_zero123.evaluate_MUXIC500 --model stable_zero123
```

Mean PSNR was **13.057660 dB** and global SSIM was **0.545768**.
The evaluator writes the scores to `outputs/gso_stable_zero123/metrics.json`.
