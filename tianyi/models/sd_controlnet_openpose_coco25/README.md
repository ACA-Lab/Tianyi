# lllyasviel/sd-controlnet-openpose

M001185 uses the SD 1.5 EMA checkpoint, its CLIP text encoder and a dedicated ControlNet. Inference runs on one A100 at 512 × 512 with FP16, 20 UniPC steps and CFG 7. [ControlNet weights](https://huggingface.co/lllyasviel/sd-controlnet-openpose/tree/df796456519d1ac5dbe674caa0653fcc9673bca8)

The 25 source images use the frozen COCO validation captions and person keypoints. Green lines connect visible joints and red markers locate annotated points. CLIP ViT-L/14 ranks all 25 captions for each generated image. R-Precision@1 counts a match when the original caption ranks first. This measures text-image retrieval, independently of pose fidelity. [COCO keypoint annotations, CC BY 4.0](https://cocodataset.org/#termsofuse) · [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41)

Example input · [pose.png](pose.png)

```sh
bash tianyi/models/sd_controlnet_openpose_coco25/run.sh \
  --image /workspace/tianyi/models/sd_controlnet_openpose_coco25/pose.png \
  --prompt 'A dancer on stage.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```sh
python3 evaluation/coco_control/evaluate.py --model sd_controlnet_openpose_coco25
```

Archived run `M001185-openpose25-20261128` scored **0.9200000000** across 25 images.
