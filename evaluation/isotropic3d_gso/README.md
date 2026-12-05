# Isotropic3D on GSO Tableware Set

```bash
python -m evaluation.isotropic3d_gso.evaluate
```

The fixture uses IBRNet render 0 for conditioning and two other renders of the same Google Scanned Objects asset as independent references. The archived one-A100 run used seed 42 and 1,000 optimization steps. The scorer samples eight fixed frames from the 120-view RGB turntable and computes polynomial KID on 2,048-dimensional torchvision Inception-v3 features. [IBRNet renderings](https://github.com/googleinterns/IBRNet#e-google-scanned-objects)

The archived KID proxy was **0.3690797261**. It describes one object and is sensitive to background pixels and the two-image reference set. Use `--score-only` with a complete turntable at `generated/turntable.mp4` in the output directory.
