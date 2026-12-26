# DSINE

[DSINE](https://github.com/baegwangbin/DSINE) estimates surface normals from
one RGB image and its camera intrinsics. The inference entry downloads the
DSINE v02 checkpoint from Hugging Face.

## Inference

The output is an H × W × 3 NumPy array of normals.

Example inputs · [room-rgb.jpg](../../../models/dsine/room-rgb.jpg) · [room-camera.npy](../../../models/dsine/room-camera.npy)

```bash
bash tianyi/platforms/MLU_590/dsine/run.sh \
  --image /workspace/tianyi/models/dsine/room-rgb.jpg \
  --intrinsics /workspace/tianyi/models/dsine/room-camera.npy \
  --output /outputs/normals.npy
```

## Evaluation

```bash
python3 evaluation/dsine_normals/evaluate_MLU590.py --model dsine
```

The evaluator downloads the 100 registered NYUv2 test frames and measures the
mean angular error over valid pixels, in degrees.
