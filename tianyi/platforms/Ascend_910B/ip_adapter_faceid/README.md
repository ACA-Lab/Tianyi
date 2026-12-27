# IP-Adapter FaceID on Ascend 910B

The runner downloads [FaceID](https://huggingface.co/h94/IP-Adapter-FaceID), [Realistic Vision V5.1](https://huggingface.co/SG161222/Realistic_Vision_V5.1_noVAE) and [Buffalo-L](https://huggingface.co/vladmandic/insightface-faceanalysis). It uses the largest face in the reference image.

```sh
bash tianyi/platforms/Ascend_910B/ip_adapter_faceid/run.sh --image /workspace/tianyi/models/ip_adapter_faceid/portrait.jpg \
  --prompt 'A portrait in a garden in afternoon light' --seed 42 --output /outputs/portrait.png
```

[Evaluate 100 COCO captions](../../../../evaluation/coco_face_identity/) with AntelopeV2. Missing detections score zero.

```sh
python3 -m evaluation.coco_face_identity.evaluate_ascend910b --model ip_adapter_faceid
```
