# Isotropic3D on GSO Tableware Set

```bash
python -m evaluation.isotropic3d_gso.evaluate
```

The fixture uses IBRNet render 0 for conditioning and two other renders of the same Google Scanned Objects asset as independent references. The archived one-A100 run used seed 42 and 1,000 optimization steps. The scorer samples eight fixed frames from the 120-view RGB turntable and computes polynomial KID on 2,048-dimensional torchvision Inception-v3 features. [IBRNet renderings](https://github.com/googleinterns/IBRNet#e-google-scanned-objects)

The archived KID proxy was **0.3690797261**. It describes one object and is sensitive to background pixels and the two-image reference set. Use `--score-only` with a complete turntable at `generated/turntable.mp4` in the output directory.

## MetaX C500

Follow the [Isotropic3D setup](../../tianyi/platforms/MUXI_C500/isotropic3d/README.md#inference)
to build the image and configure the render node and noise table. The evaluator
downloads the IBRNet renderings and uses views 25 and 245 as references.

```sh
python3 -m evaluation.isotropic3d_gso.evaluate_MUXIC500
```

The run uses seed 42 and mixed FP16 precision. Guidance changes over the first
80 steps and ambient-only lighting lasts 500 steps. FFmpeg extracts eight
frames at intervals of 17, starting at frame 0. The CPU scorer uses the
[Inception-v3 weights](https://download.pytorch.org/models/inception_v3_google-1a9a5a14.pth)
from Torch Hub and writes `outputs/isotropic3d_gso_muxic500/metrics.json`.
Use `--score-only` to score an existing `generated/turntable.mp4` under `--output-dir`.

## MLU590

[Build the MLU590 image](../../dockerfiles/README.md#mlu590-images) and run the [model example](../../tianyi/platforms/MLU_590/isotropic3d/README.md) from the repository root.

```bash
python3 evaluation/isotropic3d_gso/evaluate_MLU590.py --model isotropic3d
```
