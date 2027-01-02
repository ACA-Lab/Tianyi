# COCO val2014 OpenPose adherence

```bash
python3 evaluation/coco_openpose/evaluate.py --model thibaud_openpose_sdxl
python3 evaluation/coco_openpose/evaluate.py --model t2i_adapter_openpose_sdxl
python3 evaluation/coco_openpose/evaluate.py --model raulc_flux_openpose
```

The evaluator downloads the [2014 COCO annotations](https://cocodataset.org/#download) and samples 100 distinct validation images using seed 42. It draws the largest eligible annotated person in each image as a colored skeleton with white joints on black. Eligible people have at least 12 labeled and eight visible joints. Their boxes must cover at least 4% of the image and span at least 70 × 100 pixels. Each condition uses the caption `full-body photo of one person` with seeds 42–141.

[Detectron2 Keypoint R-CNN R50-FPN 3x](https://github.com/facebookresearch/detectron2/blob/v0.6/MODEL_ZOO.md#coco-person-keypoint-detection-baselines-with-keypoint-r-cnn) selects the person with the highest OKS against the target from detections with score ≥ 0.5. Unmatched images contribute zero to the mean. OKS uses labeled joints and the transformed segmentation area. PCK uses visible joints, confidence ≥ 0.05, and distance normalized by the square root of the transformed bounding-box area. The evaluator writes per-image predictions and the aggregate scores to the output directory.

Generation uses the CUDA 12.4 A100 image. Scoring uses Detectron2 0.6 in the CUDA 11.7 evaluation image. The archived scorer used Detectron2 0.6 with PyTorch 2.6 and CUDA 12.4.

## MUXI C500

The C500 evaluator uses the same COCO annotations, pose maps and threshold. Both SDXL models run generation on the selected card and Detectron2 on the CPU. [C500 inference](../../tianyi/platforms/MUXI_C500/thibaud_openpose_sdxl/README.md)

~~~sh
python3 -m evaluation.coco_openpose.evaluate_MUXIC500 --model thibaud_openpose_sdxl
~~~

The [TencentARC SDXL adapter](../../tianyi/platforms/MUXI_C500/t2i_adapter_openpose_sdxl/README.md)
uses 512 × 512 pose maps and seeds 42–141. The evaluator averages object
keypoint similarity over all 100 images, counting missed detections as zero.

```sh
python3 -m evaluation.coco_openpose.evaluate_MUXIC500 --model t2i_adapter_openpose_sdxl
```

[Raulc FLUX OpenPose](../../tianyi/platforms/MUXI_C500/raulc_flux_openpose/README.md)
runs both generation and Detectron2 on the selected C500. Set
`TIANYI_ASSET_DIR` as described in the inference guide. The evaluator
renders 100 pose maps at 512 × 512 and uses seeds 42–141.

```sh
python3 -m evaluation.coco_openpose.evaluate_MUXIC500 --model raulc_flux_openpose
```

Detectron2 found a person in 52 C500 outputs and 53 A100 outputs.
Mean OKS across all 100 images was 0.103070 on C500 and 0.101065 on A100.
