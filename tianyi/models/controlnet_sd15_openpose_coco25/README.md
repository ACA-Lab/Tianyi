# lllyasviel/control_v11p_sd15_openpose

M001174 uses the SD 1.5 EMA checkpoint, its CLIP text encoder and a dedicated ControlNet. Inference runs on one A100 at 512 × 512 with FP16, 20 UniPC steps and CFG 7. [ControlNet weights](https://huggingface.co/lllyasviel/control_v11p_sd15_openpose/tree/9ae9f970358db89e211b87c915f9535c6686d5ba)

The 25 source images use the frozen COCO validation captions and person keypoints. Green lines connect visible joints and red markers locate annotated points. CLIP ViT-L/14 ranks all 25 captions for each generated image. R-Precision@1 counts a match when the original caption ranks first. This measures text-image retrieval, independently of pose fidelity. [COCO keypoint annotations, CC BY 4.0](https://cocodataset.org/#termsofuse) · [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41)

Example input · [pose.png](pose.png)

```sh
bash tianyi/models/controlnet_sd15_openpose_coco25/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_openpose_coco25/pose.png \
  --prompt 'A dancer on stage.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```sh
python3 evaluation/coco_control/evaluate.py --model controlnet_sd15_openpose_coco25
```

Archived run `M001174-openpose25-20261128` scored **0.9600000000** across 25 images.
