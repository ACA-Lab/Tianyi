# NVComposer RealEstate10K diagnostic

This evaluation uses one RealEstate10K test scene with two context images and three held-out images from the pixelSplat view index. It fetches the community mirror at a fixed revision and checks the five frame hashes against the A100 archive. The model generates 14 views along a spherical camera path at seed 42. [RealEstate10K](https://google.github.io/realestate10k/) · [Mirror](https://huggingface.co/datasets/yiren-lu/re10k_pixelsplat)

```sh
bash scripts/run_a100.sh a100-cu124-nvcomposer \
  python -m evaluation.nvcomposer_re10k.evaluate
```

The archived unpaired KID was **0.11085294105194432**. The scorer compares the 14 decoded frames with the three held-out images using ImageNet Inception-v3 features. The frames are correlated and the spherical path differs from the held-out camera trajectory, so the score is a single-scene appearance diagnostic. Add `--score-only` to evaluate an existing `generated.mp4` in the output directory.

### NVComposer on C500

The [C500 launcher](../../tianyi/platforms/MUXI_C500/nvcomposer/README.md) uses frames 52 and 101 as context. The CPU scorer decodes the generated video with PyAV 17.1 and compares all 14 frames with frames 69, 84 and 95. It reads the RGB pixels from lossless PNG files and writes KID to `outputs/nvcomposer/re10k-muxic500/metrics.json`.

```sh
python3 -m evaluation.nvcomposer_re10k.evaluate_MUXIC500 --model nvcomposer
```
