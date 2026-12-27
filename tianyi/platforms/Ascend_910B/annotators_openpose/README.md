# OpenPose BODY_18 on Ascend 910B

Detect body keypoints with [ControlNet’s OpenPose weights](https://huggingface.co/lllyasviel/Annotators/blob/982e7edaec38759d914a963c48c4726685de7d96/body_pose_model.pth). The detector writes `pose.png` and `keypoints.json` at the input resolution.

```sh
tianyi/platforms/Ascend_910B/annotators_openpose/run.sh \
  --image /workspace/tianyi/models/annotators_openpose/person.jpg --output-dir /outputs/pose
```

Measure COCO keypoint AP on the [100 validation images](../../../../evaluation/coco_body_keypoints/) from [COCO 2017](https://cocodataset.org/#download). Use `--score-only` to rescore saved detections.

```sh
python3 -m evaluation.coco_body_keypoints.evaluate_ascend910b
```
