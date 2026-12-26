# Xinsir OpenPose ControlNet SDXL on MLU590

This SDXL ControlNet uses a pose map and a text prompt to generate an image. The launcher downloads the pinned SDXL and ControlNet weights from Hugging Face. [ControlNet](https://huggingface.co/xinsir/controlnet-openpose-sdxl-1.0/tree/23f966cd5cfdd3f7729c903e243d87152162d2b7) · [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c)

## Inference

Example input · [pose.png](../../../models/xinsir_openpose_sdxl/pose.png)

```sh
bash tianyi/platforms/MLU_590/xinsir_openpose_sdxl/run.sh \
  --image /workspace/tianyi/models/xinsir_openpose_sdxl/pose.png \
  --prompt 'A full-body photo of a person standing with arms slightly out' \
  --seed 42 --output /outputs/cyclist.png
```

The FP16 pipeline uses the same 768 × 576 output size, 20 DPM-Solver steps, guidance 7.5 and ControlNet scale 1 as A100.

## Evaluation

```sh
python3 evaluation/coco_person_control/evaluate_MLU590.py --model xinsir_openpose_sdxl
```

The evaluator downloads 100 COCO val2014 images and draws the pose maps from their keypoint annotations. It reports the mean CLIP ViT-L/14 cosine against the COCO captions in `metrics.json`.
