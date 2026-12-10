# ControlNet Annotators OpenPose

Detect BODY_18 keypoints at the input image's native dimensions on one A100.
The inference entry point saves a pose map and raw candidate and person
arrays. [Weights](https://huggingface.co/lllyasviel/Annotators/tree/982e7edaec38759d914a963c48c4726685de7d96) · [ControlNet implementation](https://github.com/lllyasviel/ControlNet/tree/ed85cd1e25a5ed592f7d8178495b4483de0331bf/annotator/openpose)

Example input · [person.jpg](person.jpg)

```sh
bash tianyi/models/annotators_openpose/run.sh --image /workspace/tianyi/models/annotators_openpose/person.jpg \
  --output-dir /outputs/pose
```

[COCO body keypoint evaluation](../../../evaluation/coco_body_keypoints/)
