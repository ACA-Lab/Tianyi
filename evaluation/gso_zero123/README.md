# Zero-1-to-3 on Google Scanned Objects

The evaluation downloads the public IBRNet renderings and uses ten objects with one source and four target views each. The archived nominal-angle diagnostic yielded **14.867199337461335 dB** PSNR and **0.6329579438435422** global SSIM. With the published per-view relative cameras, the archived scores were **15.704589238158155 dB** and **0.6995025038820877**. [Frozen view list](fixtures.json)

```sh
bash scripts/run_a100.sh a100-cu124-zero123 python -m evaluation.gso_zero123.evaluate
bash scripts/run_a100.sh a100-cu124-zero123 python -m evaluation.gso_zero123.evaluate --calibrated --output-dir /outputs/gso_zero123_calibrated
```
