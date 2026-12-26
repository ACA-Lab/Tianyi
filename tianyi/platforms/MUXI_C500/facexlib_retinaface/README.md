# FaceXLib RetinaFace on MetaX C500

[RetinaFace ResNet50](https://github.com/xinntao/facexlib/tree/260620ae93990a300f4b16448df9bb459f1caba9)
detects faces in a photo. The C500 launcher uses the [A100 inference
code](../../../models/facexlib_retinaface/infer.py) with the same FP32 weights,
image resizing and detection thresholds.

## Inference

Follow the [C500 setup](../README.md#setup). The first run downloads the [FaceXLib checkpoint](https://huggingface.co/leonelhs/facexlib)
from Hugging Face.

Example input · [group.jpg](../../../models/facexlib_retinaface/group.jpg)

```sh
bash tianyi/platforms/MUXI_C500/facexlib_retinaface/run.sh \
  --image /workspace/tianyi/models/facexlib_retinaface/group.jpg \
  --output /outputs/detections.json
```

Each detection in `outputs/detections.json` contains a confidence score
and the top-left and bottom-right corners of the face box in pixels.

## Evaluation

Run the [WIDER FACE evaluation](../../../../evaluation/wider_face/README.md)
to score the same 100 validation images used on A100.

```sh
python3 evaluation/wider_face/evaluate_MUXIC500.py --model facexlib_retinaface
```

The archived average precision at IoU 0.5 was **0.818375** on C500 and
**0.818011** on A100.
