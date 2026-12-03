# FLUX.1 Depth on COCO

```sh
python3 evaluation/flux_depth_coco/evaluate.py --model flux_1_depth_dev
```

The evaluator takes positions 0, 2, 5, 8, 11, 14, 17, 20, 22 and 24 from the frozen 25-image COCO 2014 validation subset. It fetches the ten original JPEGs, center-crops them to 512 × 512, and uses the recorded COCO captions and seed 42 for all ten generations. [COCO 2014](https://cocodataset.org/#download) · [Frozen subset](../coco_control/samples.json)

Depth Anything V1 Large produces the conditioning map and estimates output depth after inference. The scorer computes Spearman correlation on the two grayscale maps for each image and averages the ten correlations. This measures depth-estimator consistency. The run saves condition images, generated images and per-image scores under `outputs/flux_1_depth_dev/flux_depth_coco/`. [Depth checkpoint](https://huggingface.co/LiheYoung/depth-anything-large-hf/tree/27ccb0920352c0c37b3a96441873c8d37bd52fb6)
