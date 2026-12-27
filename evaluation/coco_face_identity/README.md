# Face identity on COCO person captions

InstantID uses 100 person captions from COCO val2014 and the author's fixed reference portrait. Each generation uses a single image, 768×768 resolution, 25 steps, guidance 5.0, and ControlNet and IP-Adapter scales of 0.8. Seeds range from 42 to 141 in caption order. [COCO annotations](https://cocodataset.org/#download) · [Reference portrait](https://github.com/instantX-research/InstantID/blob/2145b67f9607da6234702063692330185f374486/examples/yann-lecun_resize.jpg)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The evaluator downloads the captions, prepares the generation requests, and scores the generated faces with InsightFace on CPU. It writes the aggregate score and individual cosines to `metrics.json`. The archived coverage-adjusted mean was 0.784049 on C500 and 0.793963 on A100. [C500 image](../../dockerfiles/Dockerfile_MUXIC500)

```sh
python3 -m evaluation.coco_face_identity.evaluate_MUXIC500 --model instantid
```

Kolors FaceID Plus uses the same 100 person captions and shared reference
on A100 and C500. The evaluator uses antelopev2 with CPU scoring and
assigns zero to an output when a face is missing.
[C500 inference](../../tianyi/platforms/MUXI_C500/kolors_faceid_plus/README.md)

```sh
python3 -m evaluation.coco_face_identity.evaluate_MUXIC500 --model kolors_faceid_plus
```

StoryMaker uses the same 100 COCO captions and the author's reference face
and mask on A100, C500 and Ascend 910B. The CPU evaluator uses InsightFace buffalo_l.
[C500 inference](../../tianyi/platforms/MUXI_C500/storymaker/README.md) · [910B inference](../../tianyi/platforms/Ascend_910B/storymaker/)

```sh
python3 -m evaluation.coco_face_identity.evaluate_MUXIC500 --model storymaker
python3 -m evaluation.coco_face_identity.evaluate_ascend910b --model storymaker
```

## IP-Adapter FaceID on MetaX C500

Both platforms use the same 100 captions and reference portrait. The CPU
scorer normalizes the AntelopeV2 embeddings in float64 and compares the
largest face in each output with the reference. Missing detections count
as zero. The scorer writes the per-image cosines, mean and 95% bootstrap
interval to `metrics.json`.
[C500 FaceID inference](../../tianyi/platforms/MUXI_C500/ip_adapter_faceid/README.md)

```sh
python3 -m evaluation.coco_face_identity.evaluate_MUXIC500 --model ip_adapter_faceid
```

## PhotoMaker V1 on MetaX C500

Build the [shared C500 image](../../tianyi/platforms/MUXI_C500/photomaker_v1/README.md) and set `MUXI_RENDER_DEVICE` to the allocated render node. The evaluator downloads the [COCO val2014 captions](https://cocodataset.org/#download), the [PhotoMaker reference portrait](https://github.com/TencentARC/PhotoMaker/tree/060b4fcb10b76a4554edf565d6106b7e36c968f0/examples/lenna_woman) and the [buffalo_l face models](https://huggingface.co/vladmandic/insightface-faceanalysis).

```sh
python3 -m evaluation.coco_face_identity.evaluate_MUXIC500 --model photomaker_v1
```

Both platforms use the same 100 captions and CPU seeds 42 through 141. InsightFace compares the largest detected face in each output with the reference. A missing face contributes zero to the mean. C500 detected 83 faces and scored 0.068275. A100 detected 84 and scored 0.070222.

## PhotoMaker V2 on MetaX C500

Follow the [PhotoMaker V2 setup](../../tianyi/platforms/MUXI_C500/photomaker_v2/README.md#inference)
and run the evaluator from the repository root.

```sh
python3 -m evaluation.coco_face_identity.evaluate_MUXIC500 --model photomaker_v2
```

The evaluator pairs 100 [COCO val2014 captions](https://cocodataset.org/#download)
with the [PhotoMaker reference portrait](https://github.com/TencentARC/PhotoMaker/tree/060b4fcb10b76a4554edf565d6106b7e36c968f0/examples/lenna_woman).
Both platforms use seeds 42 through 141. For each image,
[antelopev2](https://huggingface.co/vladmandic/insightface-faceanalysis) runs on
the CPU and compares the largest face with the reference. A missing face counts
as zero. The C500 runner scored 0.091863 across all 100 images, compared with
0.091536 on A100. The archived C500 run scored 0.091490. All three runs
detected a face in 77 images.
