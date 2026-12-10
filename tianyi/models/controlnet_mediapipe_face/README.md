# ControlNet MediaPipe Face

Condition Stable Diffusion 1.5 on the face mesh of a reference photo and a caption. The single-A100 run uses FP16, 512 × 512 output, 20 UniPC steps and CFG 7. [ControlNet](https://huggingface.co/CrucibleAI/ControlNetMediaPipeFace/tree/f6ed75cc495674bea8bf7409ef3d0e5bfb7d8c90) · [Sampling settings](config.json)

Example input · [portrait.jpg](portrait.jpg)

```bash
bash tianyi/models/controlnet_mediapipe_face/run.sh --image /workspace/tianyi/models/controlnet_mediapipe_face/portrait.jpg --prompt 'a portrait in soft light' --seed 42 --output /outputs/face.png
python3 -m evaluation.coco_face_mesh.evaluate
```

The 11 COCO val2014 inputs had detectable faces. The score measures face-mesh line agreement within two pixels using MediaPipe on both images. An undetected output face receives zero. The archived mean F1 is **0.5120114205**. [COCO](https://cocodataset.org/)
