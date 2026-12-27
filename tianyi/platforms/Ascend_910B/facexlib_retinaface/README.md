# FaceXLib RetinaFace on Ascend 910B

Detect faces in [group.jpg](../../../models/facexlib_retinaface/group.jpg) with the [ResNet50 checkpoint](https://huggingface.co/leonelhs/facexlib). The JSON output lists pixel coordinates and confidence scores.

```bash
bash tianyi/platforms/Ascend_910B/facexlib_retinaface/run.sh --image /workspace/tianyi/models/facexlib_retinaface/group.jpg --output /outputs/faces.json
```

Measure AP at IoU 0.5 on 100 [WIDER FACE](https://huggingface.co/datasets/CUHK-CSE/wider_face) validation images.

```bash
python3 -m evaluation.wider_face.evaluate_ascend910b
```
