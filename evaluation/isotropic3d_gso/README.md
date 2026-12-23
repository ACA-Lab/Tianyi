# Isotropic3D on GSO Tableware Set

Run from the repository root after [setting up Isotropic3D](../../tianyi/platforms/MLU_590/isotropic3d/README.md).

```sh
python3 evaluation/isotropic3d_gso/evaluate_MLU590.py --model isotropic3d
```

The script downloads the [IBRNet GSO renderings](https://drive.google.com/uc?id=1tKHhH-L1viCvTuBO1xg--B_ioK7JUrrE)
and checks views 0, 25 and 245 by SHA-256. View 0 conditions the reconstruction.
Optimization runs for 1,000 steps with seed 42. The guidance schedule changes
over the first 80 steps and ambient lighting lasts 500 steps.

The CPU scorer compares eight evenly spaced frames from the 120-view video
with views 25 and 245 using Inception-v3 features and a cubic kernel.
This single-object KID proxy uses unpaired views. Lower is better.

Results are in `outputs/isotropic3d_gso-mlu590/metrics.json`. Add `--score-only`
to reuse `generated/turntable.mp4` in that directory.
