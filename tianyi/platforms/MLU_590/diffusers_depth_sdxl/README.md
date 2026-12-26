# Diffusers Depth ControlNet SDXL on MLU590

This ControlNet generates a 768 × 576 image from a caption and a relative depth map. It uses the same SDXL checkpoint and FP16 VAE as A100, with 20 DPM-Solver multistep iterations, CFG 7.5 and control strength 0.5. The models download from pinned Hugging Face revisions.

## Inference

Example input · [room-depth-control.png](../../../models/diffusers_depth_sdxl/room-depth-control.png)

```bash
bash tianyi/platforms/MLU_590/diffusers_depth_sdxl/run.sh \
  --image /workspace/tianyi/models/diffusers_depth_sdxl/room-depth-control.png \
  --prompt 'A blue box in a small room' \
  --seed 42 --output /outputs/cyclist.png
```

## Evaluation

```bash
python3 evaluation/coco_person_control/evaluate_MLU590.py --model diffusers_depth_sdxl
```

The evaluator downloads the same 100 COCO validation images as A100, generates MiDaS depth maps, and measures CLIP cosine similarity between each generated image and its caption. [Dataset and scoring](../../../../evaluation/coco_person_control/README.md)
