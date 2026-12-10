# FaceXLib RetinaFace ResNet50

The archived detection run uses one A100, FP32, confidence threshold 0.02 and NMS IoU 0.4. The output contains pixel-coordinate boxes and confidence scores. [FaceXLib](https://github.com/xinntao/facexlib/tree/260620ae93990a300f4b16448df9bb459f1caba9) · [Checkpoint](https://huggingface.co/leonelhs/facexlib/tree/d3ad6bbf8333a8f4286c9cdd71b12dc7cd66fd8a)

Example input · [group.jpg](group.jpg)

```bash
bash tianyi/models/facexlib_retinaface/run.sh --image /workspace/tianyi/models/facexlib_retinaface/group.jpg --output /outputs/faces.json
python3 -m evaluation.wider_face.evaluate
```

The evaluation selects 100 labeled validation images by cycling through sorted event categories. The archived VOC all-points AP at IoU 0.5 was **0.8180109548578789**. [WIDER FACE](https://mmlab.ie.cuhk.edu.hk/projects/WIDERFace/index.html)
