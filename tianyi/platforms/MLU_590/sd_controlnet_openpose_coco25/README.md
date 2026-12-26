# SD ControlNet OpenPose on MLU590

[OpenPose ControlNet](https://huggingface.co/lllyasviel/sd-controlnet-openpose/tree/df796456519d1ac5dbe674caa0653fcc9673bca8) guides Stable Diffusion 1.5 with a pose map and a caption. The [A100 configuration](../../../models/sd_controlnet_openpose_coco25/config.json) sets the resolution to 512 × 512, with 20 UniPC steps and guidance 7.

## Inference

The launcher downloads ControlNet from Hugging Face and the base model and text encoder from ModelScope. It uses the shared [A100 noise tables](../../../../scripts/build_mlu590_sincos.py) for the initial latents. For a new cache, run `python3 -m scripts.build_mlu590_sincos` once on an A100 with the same `HF_HOME`.

Example input · [pose.png](../../../models/sd_controlnet_openpose_coco25/pose.png)

```sh
bash tianyi/platforms/MLU_590/sd_controlnet_openpose_coco25/run.sh \
  --image /workspace/tianyi/models/sd_controlnet_openpose_coco25/pose.png \
  --prompt 'A dancer on stage.' \
  --seed 42 --output /outputs/dancer.png
```

## Evaluation

```sh
python3 evaluation/coco_pose_retrieval/evaluate_MLU590.py --model sd_controlnet_openpose_coco25
```

The evaluator draws 25 pose maps from COCO validation keypoints and generates one image per caption. CLIP ViT-L/14 ranks the 25 captions for each image. R-Precision@1 is the fraction of images whose source caption ranks first. See `outputs/sd_controlnet_openpose_coco25/coco-pose-retrieval-mlu590/result.json` for the score and individual matches.
