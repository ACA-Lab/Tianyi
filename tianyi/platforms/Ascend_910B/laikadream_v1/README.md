# LaikaDream v1 on Ascend 910B

Generate a 128 × 128 dog image with the [LaikaDream generator](https://huggingface.co/laikastudio/laikadream-v1).

```bash
bash tianyi/platforms/Ascend_910B/laikadream_v1/run.sh --seed 42 --output-dir /outputs/laikadream_v1
```

Compare 100 images with 35 [Wikimedia Commons crops](../../../../evaluation/laikadream_distribution/references.json) using FID and KID.

```bash
python3 -m evaluation.laikadream_distribution.evaluate_ascend910b
```

The evaluation downloads the current thumbnails. To reproduce the archived scores, add `--archived-crop /path/to/002.png` for the original Lafayette Square crop.
