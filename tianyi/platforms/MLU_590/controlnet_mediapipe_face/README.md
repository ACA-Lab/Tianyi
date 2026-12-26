# ControlNet MediaPipe Face on MLU590

[ControlNet MediaPipe Face](https://huggingface.co/CrucibleAI/ControlNetMediaPipeFace) guides Stable Diffusion 1.5 with the face mesh of a reference photo. The caption describes the new image. Both platforms use the [same weights and sampling settings](../../../models/controlnet_mediapipe_face/config.json) with FP16, 512 × 512 output, 20 UniPC steps and CFG 7.

## Inference

The first run downloads ControlNet and SD 1.5 from Hugging Face and CLIP from ModelScope.

Example input · [portrait.jpg](../../../models/controlnet_mediapipe_face/portrait.jpg)

```bash
bash tianyi/platforms/MLU_590/controlnet_mediapipe_face/run.sh \
  --image /workspace/tianyi/models/controlnet_mediapipe_face/portrait.jpg \
  --prompt 'a portrait in soft light' \
  --seed 42 --output /outputs/face.png
```

## Evaluation

```bash
python3 evaluation/coco_face_mesh/evaluate_MLU590.py --model controlnet_mediapipe_face
```

The evaluator downloads 11 [COCO val2014](https://cocodataset.org/) photos and checks their hashes. Each caption uses seed 42 plus its original sample index. MediaPipe runs on the host CPU inside the same image and compares mesh lines within two pixels. An undetected output face scores zero. Mean F1 was 0.512401 on MLU590 and 0.512011 on A100.
