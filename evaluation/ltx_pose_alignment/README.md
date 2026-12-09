# LTX-2 pose alignment

DWPose prepares the first 33 frames of the Lightricks walking example.
The evaluator resizes its control keypoints from the 512 × 288 annotation
canvas to the 576 × 320 output geometry. It compares them with OpenPose
COCO-18 predictions, using the largest person in each frame.

The archived **PCK@0.10 is 0.9343434343434344** (555 of 594 visible joints).
Errors are normalized by the source actor's bounding-box diagonal. This is
a pose-control proxy on one author clip using DWPose control annotations.
[Author clip](https://github.com/Lightricks/ComfyUI-LTXVideo/blob/ba2626426fb6b4255c92706c01ce31f5e795619d/example_workflows/ic_lora/man_walking.mp4)

```sh
python3 evaluation/ltx_pose_alignment/evaluate.py
```

Pass `--score-only` to reuse `generated.mp4` and its prepared guide directory.

## MetaX C500

Run the same 33-frame evaluation with the shared C500 image, or pass
`--score-only` to score an existing clip and prepared guide directory.

```sh
python3 evaluation/ltx_pose_alignment/evaluate_MUXIC500.py
```

The archived C500 PCK@0.10 is 0.9276094276094277 (551 of 594 visible joints).
Recreating the guides from the public clip and rerunning inference gave
0.9175084175084175 (545 of 594 visible joints).
