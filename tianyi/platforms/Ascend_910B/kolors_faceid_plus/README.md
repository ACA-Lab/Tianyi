# Kolors FaceID Plus on Ascend 910B

The runner downloads [Kolors](https://huggingface.co/Kwai-Kolors/Kolors-diffusers), [FaceID Plus](https://huggingface.co/Kwai-Kolors/Kolors-IP-Adapter-FaceID-Plus) and [AntelopeV2](https://huggingface.co/vladmandic/insightface-faceanalysis). It uses the largest face in the photo.

```sh
bash tianyi/platforms/Ascend_910B/kolors_faceid_plus/run.sh --image /workspace/tianyi/models/kolors_faceid_plus/portrait.jpg \
  --prompt 'A portrait in daylight' --seed 42 --output /outputs/portrait.png
```

[Evaluate face identity](../../../../evaluation/coco_face_identity/) on 100 COCO captions.

```sh
python3 -m evaluation.coco_face_identity.evaluate_ascend910b --model kolors_faceid_plus
```
