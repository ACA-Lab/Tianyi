# DSINE

[DSINE](https://github.com/baegwangbin/DSINE) estimates surface normals from
one RGB image and its camera intrinsics. The inference entry downloads the
DSINE v02 checkpoint from Hugging Face.

## Inference

Place the RGB image and its 3 × 3 NumPy intrinsics matrix under the repository.
The output is an H × W × 3 NumPy array of normals.

```bash
bash tianyi/platforms/MLU_590/dsine/run.sh \
  --image /workspace/rgb.png --intrinsics /workspace/intrinsics.npy --output /outputs/normals.npy
```

## Evaluation

```bash
python3 evaluation/dsine_normals/evaluate_MLU590.py --model dsine
```

The evaluator downloads the 100 registered NYUv2 test frames and measures the
mean angular error over valid pixels, in degrees.
