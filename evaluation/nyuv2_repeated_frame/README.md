# NYUv2 repeated-frame depth proxy

```sh
python3 evaluation/nyuv2_repeated_frame/evaluate.py --model monst3r
```

The original evaluation passed the same DSINE NYUv2 frame, `000001_img.png`, twice to the two-view model. The complete graph contains both input orders for this two-image case. Scoring uses `pred1` from the first ordered pair. The inputs have a 512-pixel long edge and produce a 384 × 512 point map. [RGB source manifest](../dsine_nyuv2/frames.jsonl) · [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)

Take the z channel of the first view's point map. Resize the matched NYUv2 filled depth map with nearest-neighbour interpolation and keep pixels with finite, positive predicted and reference depth. Fit scale and shift by least squares on these pixels and report absolute relative error and RMSE in metres. The saved point map includes confidence. This protocol has one distinct input frame and measures no temporal or multiview consistency.

On MetaX C500, use the shared C500 image.

```sh
python3 -m evaluation.nyuv2_repeated_frame.evaluate_MUXIC500 --model monst3r
```

The repeated frame yields an AbsRel of 0.050725 on C500 and 0.050730 in the
A100 reference, with 196,608 valid pixels in each run.
