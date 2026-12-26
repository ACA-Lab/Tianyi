# SAM Segmentation ControlNet on MLU590

[SAM ControlNet](https://huggingface.co/mfidabel/controlnet-segment-anything/tree/22bf4d81a4c7557287815a53e1f55279836e2bfa) uses a colored segmentation map to place objects in an image. It runs SD 1.5 in FP32 at 512 × 512 with 30 PNDM steps and guidance 7.5.

## Inference

Run from the repository root. The result is saved to `outputs/sample.png`.

Example input · [mug-regions.png](../../../models/sam_segmentation_controlnet/mug-regions.png)

```bash
tianyi/platforms/MLU_590/sam_segmentation_controlnet/run.sh \
  --image /workspace/tianyi/models/sam_segmentation_controlnet/mug-regions.png \
  --prompt 'A ceramic mug on a plain background' \
  --seed 42 --output /outputs/sample.png
```

## Evaluation

The evaluator builds 100 region maps from [COCO val2014](https://cocodataset.org/#download) with [SAM ViT-H](https://github.com/facebookresearch/segment-anything). It segments each generated image and compares region boundaries with a three-pixel tolerance.

```bash
python3 evaluation/coco_sam_segmentation/evaluate_MLU590.py --model sam_segmentation_controlnet
```

Mean boundary F1 was 0.7490 on MLU590 and 0.7519 on A100. For a sample input, copy the first map from `outputs/sam_segmentation_controlnet/coco_sam100-mlu590/conditions/000.png` to `outputs/regions.png`.
