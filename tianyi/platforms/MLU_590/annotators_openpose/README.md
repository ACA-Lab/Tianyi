# ControlNet OpenPose on MLU590

The [OpenPose annotator](https://huggingface.co/lllyasviel/Annotators/tree/982e7edaec38759d914a963c48c4726685de7d96) detects 18 body keypoints per person. It uses the same image loader and pose map renderer as the [A100 implementation](../../../models/annotators_openpose/infer.py).

## Inference

The command writes a pose map (`pose.png`) and joint coordinates (`keypoints.json`) to `outputs/pose/`.

Example input · [person.jpg](../../../models/annotators_openpose/person.jpg)

```bash
tianyi/platforms/MLU_590/annotators_openpose/run.sh \
  --image /workspace/tianyi/models/annotators_openpose/person.jpg \
  --output-dir /outputs/pose
```

## Evaluation

The evaluator uses 100 [COCO 2017 validation images](../../../../evaluation/coco_body_keypoints/README.md) at their original dimensions. It maps BODY_18 joints to the 17 COCO keypoints before computing average precision.

```bash
python3 evaluation/coco_body_keypoints/evaluate_MLU590.py --model annotators_openpose
```

Keypoint AP was 0.275865 on MLU590 and 0.275781 on A100.
