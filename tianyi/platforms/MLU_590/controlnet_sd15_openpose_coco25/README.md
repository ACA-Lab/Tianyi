# ControlNet 1.1 OpenPose on MLU590

[OpenPose ControlNet](https://huggingface.co/lllyasviel/control_v11p_sd15_openpose/tree/9ae9f970358db89e211b87c915f9535c6686d5ba) guides Stable Diffusion 1.5 with a pose map. The launcher uses the [A100 settings](../../../models/controlnet_sd15_openpose_coco25/config.json) for 512 × 512 images, 20 UniPC steps and guidance 7.

## Inference

The runner reads the joint markers and connecting lines directly from the image.

Example input · [pose.png](../../../models/controlnet_sd15_openpose_coco25/pose.png)

```sh
bash tianyi/platforms/MLU_590/controlnet_sd15_openpose_coco25/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_openpose_coco25/pose.png \
  --prompt 'A dancer on stage.' \
  --seed 42 --output /outputs/dancer.png
```

## Evaluation

The evaluator draws pose maps from 25 COCO validation annotations and generates one image per caption. CLIP ViT-L/14 ranks all 25 captions for each image. R-Precision@1 measures how often the source caption ranks first.

```sh
python3 evaluation/coco_pose_retrieval/evaluate_MLU590.py --model controlnet_sd15_openpose_coco25
```

The score and per-image matches are in `outputs/controlnet_sd15_openpose_coco25/coco-pose-retrieval-mlu590/result.json`.
