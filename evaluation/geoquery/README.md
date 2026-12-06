# GeoQuery Kitchen evaluation

```sh
scripts/run_a100.sh a100-cu124-geoquery python -m evaluation.geoquery.evaluate
```

The evaluator downloads the official Mip-NeRF 360 Kitchen frames and camera metadata. It predicts DA3 depth from nine training frames and uses the 44 archived PyCOLMAP training tracks to set the scale for point-cloud initialization. The camera poses come from the dataset's full-scene COLMAP metadata. The run uses 3,000 optimization steps and then scores 35 held-out views at 779 × 520.

| Output | PSNR (dB) | SSIM | LPIPS AlexNet |
| --- | ---: | ---: | ---: |
| GeoQuery refined | 17.6898852 | 0.4161267 | 0.4276984 |
| Raw render | 17.7604755 | 0.4277057 | 0.5982199 |

These are archived A100 scores for the custom DA3 initializer. The evaluator writes per-view scores and macro means to `outputs/geoquery/`. [Mip-NeRF 360](https://jonbarron.info/mipnerf360/)
