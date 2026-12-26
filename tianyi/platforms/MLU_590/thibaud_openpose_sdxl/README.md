# Thibaud OpenPose ControlNet SDXL

Generate a 1024 × 1024 image from a colored pose map and a caption. The launcher
downloads the pinned [ControlNet checkpoint](https://huggingface.co/thibaud/controlnet-openpose-sdxl-1.0/tree/1db673ed3dad75181fcf2e24f827597fe34e97b7)
and the [SDXL base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0).
Inference uses 25 Euler steps, guidance 5, and a CPU generator for the seed.

Put the pose map in the directory mounted as `/outputs`.

```sh
bash tianyi/platforms/MLU_590/thibaud_openpose_sdxl/run.sh --image /outputs/input_pose.png \
    --prompt "full-body photo of one person" --seed 42 --output /outputs/result.png
```

```sh
python3 evaluation/coco_openpose/evaluate_MLU590.py --model thibaud_openpose_sdxl
```

The benchmark renders 100 pose maps from COCO val2014 annotations and scores
the generated poses with Detectron2 Keypoint R-CNN. The mean OKS includes images
where the detector finds no person.
