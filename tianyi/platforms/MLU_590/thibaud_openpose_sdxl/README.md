# Thibaud OpenPose ControlNet SDXL

Generate a 1024 × 1024 image from a colored pose map and a caption. The launcher
downloads the pinned [ControlNet checkpoint](https://huggingface.co/thibaud/controlnet-openpose-sdxl-1.0/tree/1db673ed3dad75181fcf2e24f827597fe34e97b7)
and the [SDXL base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0).
Inference uses 25 Euler steps, guidance 5, and a CPU generator for the seed.

Example input · [pose.png](../../../models/thibaud_openpose_sdxl/pose.png)

```sh
bash tianyi/platforms/MLU_590/thibaud_openpose_sdxl/run.sh \
  --image /workspace/tianyi/models/thibaud_openpose_sdxl/pose.png \
  --prompt 'A full-body photo of a person standing with arms slightly out' \
  --seed 42 --output /outputs/result.png
```

```sh
python3 evaluation/coco_openpose/evaluate_MLU590.py --model thibaud_openpose_sdxl
```

The benchmark renders 100 pose maps from COCO val2014 annotations and scores
the generated poses with Detectron2 Keypoint R-CNN. The mean OKS includes images
where the detector finds no person.
