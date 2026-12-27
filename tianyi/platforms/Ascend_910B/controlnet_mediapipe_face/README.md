# MediaPipe Face ControlNet on Ascend 910B

Save a portrait as `outputs/face.jpg`. The runner extracts its face mesh and downloads [ControlNet](https://huggingface.co/CrucibleAI/ControlNetMediaPipeFace) and [SD 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5).

```bash
bash tianyi/platforms/Ascend_910B/controlnet_mediapipe_face/run.sh --image /outputs/face.jpg --prompt "A portrait in daylight" --output /outputs/portrait.png
```

Measure face mesh F1 with a two-pixel tolerance on 11 [COCO](https://cocodataset.org/) validation images.

```bash
python3 -m evaluation.coco_face_mesh.evaluate_ascend910b
```
