# FaceXLib RetinaFace ResNet50 on MLU590

RetinaFace detects faces and writes pixel-coordinate boxes and confidence scores. The runner downloads the pinned [ResNet50 checkpoint](https://huggingface.co/leonelhs/facexlib/tree/d3ad6bbf8333a8f4286c9cdd71b12dc7cd66fd8a) from Hugging Face. It uses FP32, a confidence threshold of 0.02 and an NMS threshold of 0.4.

Example input · [group.jpg](../../../models/facexlib_retinaface/group.jpg)

```sh
bash tianyi/platforms/MLU_590/facexlib_retinaface/run.sh \
  --image /workspace/tianyi/models/facexlib_retinaface/group.jpg \
  --output /outputs/faces.json
```

```sh
python3 evaluation/wider_face/evaluate_MLU590.py --model facexlib_retinaface
```

The evaluation downloads the WIDER FACE validation set and uses the same 100 images and VOC all-points AP at IoU 0.5 as A100.
