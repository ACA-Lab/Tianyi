# 7-Scenes reference-depth evaluation

Use every tenth frame from 0 through 70 in Chess test sequence 03. The model takes all eight RGB frames. Its first point map provides the reference depth prediction. [Microsoft 7-Scenes dataset](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/)

The scorer discards Kinect values 0 and 65535, converts millimeters to meters, resizes the first depth map to 299 × 224 using nearest-neighbor interpolation and center-crops it to 224 × 224. Over positive finite pixels, it scales predictions by median(reference / prediction) and records AbsRel and δ₁.

```sh
python3 evaluation/seven_scenes_reference/evaluate.py --model mv_dust3r
```

For MetaX C500, set `MUXI_RENDER_DEVICE` to the allocated render node and run:

```sh
python3 evaluation/seven_scenes_reference/evaluate_MUXIC500.py --model mv_dust3r
```

The C500 scores are in `outputs/mv_dust3r/seven_scenes_reference_muxic500/metrics.json`.
