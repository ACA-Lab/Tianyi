# ControlNet Annotators OpenPose on MetaX C500

OpenPose detects BODY_18 keypoints using the original ControlNet body detector. It reads images at their native resolution and saves a pose map with the detected joints and person assignments. [ControlNet implementation](https://github.com/lllyasviel/ControlNet/tree/ed85cd1e25a5ed592f7d8178495b4483de0331bf/annotator/openpose) · [Weights](https://huggingface.co/lllyasviel/Annotators/tree/982e7edaec38759d914a963c48c4726685de7d96)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example input · [person.jpg](../../../models/annotators_openpose/person.jpg)

```sh
bash tianyi/platforms/MUXI_C500/annotators_openpose/run.sh \
  --image /workspace/tianyi/models/annotators_openpose/person.jpg \
  --output-dir /outputs/pose
```

The [COCO body keypoint evaluation](../../../../evaluation/coco_body_keypoints/README.md) reports OKS AP on the same 100 val2017 images on both platforms.

```sh
python3 -m evaluation.coco_body_keypoints.evaluate_MUXIC500
```
