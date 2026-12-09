# COCO SAM segmentation evaluation

The evaluation reconstructs the 100 reference images from COCO val2014, runs SAM ViT-H to prepare the region maps, and generates one image per caption and map. SAM ViT-H segments each generated image. The scorer averages boundary F1 across the 100 pairs with a three-pixel square tolerance. The evaluator downloads the photos and SAM checkpoint from their publishers. [COCO](https://cocodataset.org/#download) · [Segment Anything](https://github.com/facebookresearch/segment-anything)

## A100

~~~sh
python3 -m evaluation.coco_sam_segmentation.evaluate
~~~

## MetaX C500

Set up the [C500 inference image and device](../../tianyi/platforms/MUXI_C500/sam_segmentation_controlnet/README.md) before starting the evaluation.

~~~sh
python3 -m evaluation.coco_sam_segmentation.evaluate_MUXIC500
~~~

Use `--output-dir` to select where the run stores its images and `metrics.json`. The archived mean boundary F1 was 0.751873 on A100 and 0.739537 on C500.
