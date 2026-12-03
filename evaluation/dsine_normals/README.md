# DSINE NYUv2 surface normals

```sh
python3 evaluation/dsine_normals/evaluate.py --model dsine
```

The 100 test cases come from the DSINE evaluation ZIP. Each case uses the original 640 × 480 RGB image, its camera intrinsic matrix and its RGB-encoded ground-truth normals. The reader downloads the selected members by byte range. [Frame manifest](../dsine_nyuv2/frames.jsonl) · [DSINE evaluation data](https://github.com/baegwangbin/DSINE/tree/ef0c2afa32b4dd19cb8ca4567c652802cd92591c)

For valid reference pixels (nonzero RGB), map the reference channels from [0, 255] to [−1, 1]. Compute the angle between the normalized prediction and reference vectors in degrees. The reported value is the arithmetic mean of the 100 frame means. Each prediction is saved as float32 alongside the per-frame means, medians and valid pixel counts.
