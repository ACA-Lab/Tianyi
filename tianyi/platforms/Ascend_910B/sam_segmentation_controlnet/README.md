# SAM Segmentation ControlNet on Ascend 910B

Use a color segmentation map as input. The runner downloads [ControlNet](https://huggingface.co/mfidabel/controlnet-segment-anything) and [SD 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5).

```bash
bash tianyi/platforms/Ascend_910B/sam_segmentation_controlnet/run.sh \
  --image /outputs/input.png --prompt "a photo of a bench" --output /outputs/result.png
```

Measure boundary F1 on 100 [COCO](https://cocodataset.org/#download) conditions. The evaluator downloads [SAM ViT-H](https://github.com/facebookresearch/segment-anything#model-checkpoints) to extract masks.

```bash
python3 -m evaluation.coco_sam_segmentation.evaluate_ascend910b
```
