# Xinsir OpenPose ControlNet SDXL

Generate an image from a pose map and caption. The A100 run used green limbs and red joints, 768 × 576 output, 20 DPM-Solver multistep iterations, CFG 7.5 and control strength 1. [ControlNet weights](https://huggingface.co/xinsir/controlnet-openpose-sdxl-1.0/tree/23f966cd5cfdd3f7729c903e243d87152162d2b7) · [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c)

Example input · [pose.png](pose.png)

```sh
bash tianyi/models/xinsir_openpose_sdxl/run.sh --image /workspace/tianyi/models/xinsir_openpose_sdxl/pose.png --prompt "A full-body photo of a person standing with arms slightly out" --seed 42 --output /outputs/cyclist.png
python3 evaluation/coco_person_control/evaluate.py --model xinsir_openpose_sdxl
```

The mean CLIP ViT-L/14 cosine between the 100 generated images and their COCO captions was **0.2562746228277683**. [Evaluation](../../../evaluation/coco_person_control)
