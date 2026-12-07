# FaceXLib RetinaFace on MetaX C500

RetinaFace ResNet50 outputs face bounding boxes and their confidence scores. C500 uses the same FP32 checkpoint, resizing and detection thresholds as A100. [Model weights](https://huggingface.co/leonelhs/facexlib/tree/d3ad6bbf8333a8f4286c9cdd71b12dc7cd66fd8a) · [Author source](https://github.com/xinntao/facexlib/tree/260620ae93990a300f4b16448df9bb459f1caba9)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), set `MUXI_RENDER_DEVICE` to the allocated render node and place an image in the host's `outputs` directory. The first run downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/facexlib_retinaface/run.sh --image /outputs/photo.jpg --output /outputs/detections.json
python3 evaluation/wider_face/evaluate_MUXIC500.py --model facexlib_retinaface
```

The evaluator downloads the 100-image WIDER validation subset and writes the detections and metrics as JSON. The archived AP at IoU 0.5 was **0.818375** on C500 and **0.818011** on A100. [Evaluation](../../../../evaluation/wider_face)
