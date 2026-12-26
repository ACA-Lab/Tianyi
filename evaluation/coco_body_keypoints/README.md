# COCO val2017 body keypoints

The evaluation uses 100 frozen COCO val2017 images, each with at least one
annotated non-crowd person with keypoints. The subset was selected by
sorting the eligible image IDs by SHA-256 with the prefix
`M001164-COCO-val-keypoints-100-v1:`. Images and keypoint annotations come
from the official release.

The scorer maps BODY_18 to COCO-17 and runs COCOeval with the default OKS
thresholds, 0.50 through 0.95. The archived **AP is 0.27578078194236594**
and **AP50 is 0.4801977409979351** for the body detector. [COCO keypoint evaluation](https://cocodataset.org/#keypoints-eval)

```sh
python3 evaluation/coco_body_keypoints/evaluate.py
```

Pass `--score-only` to reuse the raw detections in the output directory.

On MetaX C500, build the [shared image](../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. The evaluation uses
the same COCO images, BODY_18 checkpoint and OKS thresholds.

```sh
python3 -m evaluation.coco_body_keypoints.evaluate_MUXIC500
```
