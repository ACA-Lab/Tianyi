# COCO conditional generation

For each of 100 COCO 2014 validation photographs, the evaluator downloads the original JPEG and uses its lowest-ID caption. For Canny models, OpenCV extracts Canny edges at thresholds 100 and 200 from the full-resolution grayscale photograph. The model receives the RGB edge map resized with Lanczos to 768 × 576, the original caption and seed 42 plus its sample index. [Caption selection](../coco_person_rgbd) · [COCO](https://cocodataset.org/#download)

CLIP ViT-L/14 encodes batches of eight caption/output pairs. The primary score is the mean cosine of matching text and image embeddings. For Canny models, the scorer also compares generated Canny edges to the original map resized by nearest neighbor. A 3 × 3 square neighborhood permits one pixel of displacement in precision and recall. The second score averages F1 across the 100 images. [CLIP weights](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41)

For the OpenPose adapter, the evaluator draws COCO’s annotated joints and limbs at each photograph’s original size. It draws people with more labeled joints first, breaking ties by mask area and annotation ID. All 100 condition maps match the recorded PNGs. The model is scored on caption alignment.

For depth conditioning, DPT-Hybrid MiDaS processes each original RGB photograph. The evaluator resizes the prediction to 576 × 768 with bicubic interpolation, rescales its minimum and maximum to 0 and 255, then rounds to an 8-bit RGB map. The reported metric is RGB-caption alignment. [Depth estimator](https://huggingface.co/Intel/dpt-hybrid-midas/tree/fc1dad95a6337f3979a108e336932338130255a0)

```sh
python3 evaluation/coco_person_control/evaluate.py --model diffusers_canny_sdxl
```

## ZoeDepth ControlNet SDXL on MLU590 and MetaX C500

Reuse the `conditions/` directory from the [A100 evaluation](../../tianyi/models/diffusers_zoe_depth_sdxl/README.md)
or prepare just the depth maps on an A100 host.

```sh
python3 -m evaluation.coco_person_control.evaluate_MUXIC500 \
  --model diffusers_zoe_depth_sdxl --prepare-only
```

The A100 image downloads the COCO validation inputs and the
[ZoeDepth NK checkpoint](https://github.com/isl-org/ZoeDepth/releases/tag/v1.0).
It applies the reversed grayscale palette and resizes each RGB map to
768 × 576 with Lanczos. Share `outputs/diffusers_zoe_depth_sdxl/coco_person_control/conditions/`
with the MLU590 host and the [C500 host](../../tianyi/platforms/MUXI_C500/diffusers_zoe_depth_sdxl/README.md).

```sh
python3 -m evaluation.coco_person_control.evaluate_MLU590 \
  --model diffusers_zoe_depth_sdxl --conditions-dir /path/to/conditions
python3 -m evaluation.coco_person_control.evaluate_MUXIC500 \
  --model diffusers_zoe_depth_sdxl --conditions-dir /path/to/conditions
```

C500 reads all 100 maps unchanged and uses the same COCO captions and seeds
as A100. The mean CLIP-L/14 cosine was **0.26404** on C500 and **0.25768** on
A100. Both runs included the same 22 all-zero maps. This score measures
caption alignment only.

## Diffusers Depth ControlNet SDXL on MetaX C500

On A100, use [DPT-Hybrid MiDaS](https://huggingface.co/Intel/dpt-hybrid-midas)
to prepare the 100 depth maps from the COCO validation images.

```sh
python3 -m evaluation.coco_person_control.evaluate_MUXIC500 \
  --model diffusers_depth_sdxl --prepare-only
```

Make `outputs/diffusers_depth_sdxl/coco_person_control/conditions/` available
on the [C500 host](../../tianyi/platforms/MUXI_C500/diffusers_depth_sdxl/README.md).
Pass that directory to the evaluator to reuse the maps with the same captions
and seeds 42–141.

```sh
python3 -m evaluation.coco_person_control.evaluate_MUXIC500 \
  --model diffusers_depth_sdxl --conditions-dir /path/to/conditions
```

The mean CLIP-L/14 cosine between each generated image and its caption was
**0.26153** on C500 and **0.26249** on A100.

## Xinsir OpenPose ControlNet SDXL on MetaX C500

Use the [C500 setup](../../tianyi/platforms/MUXI_C500/xinsir_openpose_sdxl/README.md)
and run the benchmark from the repository root.

```sh
python3 -m evaluation.coco_person_control.evaluate_MUXIC500 \
  --model xinsir_openpose_sdxl
```

The evaluator downloads the [COCO 2014 validation images and annotations](https://cocodataset.org/#download).
It draws the 100 pose maps on CPU with the same keypoints, colors and line
widths as A100. To reuse maps prepared on A100, add
`--conditions-dir /path/to/conditions`.

The mean CLIP-L/14 cosine was **0.26152** on C500 and **0.25627** on A100.
This score measures how closely each image matches its caption. It does
not measure joint positions.

## Xinsir ControlNet Union SDXL on MetaX C500

Use the [A100 pipeline](../../tianyi/models/xinsir_union_sdxl/README.md) to
prepare all 100 [DPT-Hybrid MiDaS](https://huggingface.co/Intel/dpt-hybrid-midas/tree/fc1dad95a6337f3979a108e336932338130255a0)
depth maps from COCO 2014 validation photographs.

```sh
python3 -m evaluation.coco_person_control.evaluate_MUXIC500 \
  --model xinsir_union_sdxl --prepare-only
```

Share `outputs/xinsir_union_sdxl/coco_person_control/conditions/` with the
[C500 host](../../tianyi/platforms/MUXI_C500/xinsir_union_sdxl/README.md).
Depth mode 1 uses these maps unchanged. CLIP-L/14 measures the mean cosine
between each generated image and its original caption.

```sh
python3 -m evaluation.coco_person_control.evaluate_MUXIC500 \
  --model xinsir_union_sdxl --conditions-dir /path/to/conditions
```

## Xinsir Canny ControlNet SDXL on MetaX C500

The [C500 runner](../../tianyi/platforms/MUXI_C500/xinsir_canny_sdxl/README.md)
downloads the COCO 2014 validation images and annotations, extracts Canny
maps on CPU and generates 100 images with seeds 42–141. To reuse existing
maps, pass `--conditions-dir /path/to/conditions`.

```sh
python3 -m evaluation.coco_person_control.evaluate_MUXIC500 --model xinsir_canny_sdxl
```

The evaluator writes per-image CLIP cosine and one-pixel Canny F1 to
`samples.jsonl` and their means to `metrics.json` under
`outputs/xinsir_canny_sdxl/coco_person_control_muxic500/`.

## Diffusers Canny ControlNet SDXL on MetaX C500

The [C500 runner](../../tianyi/platforms/MUXI_C500/diffusers_canny_sdxl/README.md)
prepares Canny maps on CPU from the 100 COCO validation photographs.
Pass `--conditions-dir` to reuse the maps prepared on A100.

```sh
python3 -m evaluation.coco_person_control.evaluate_MUXIC500 --model diffusers_canny_sdxl
```

| Mean over 100 images | A100 | C500 |
| --- | ---: | ---: |
| CLIP image-caption cosine | 0.251847 | 0.254909 |
| Canny F1 with one-pixel tolerance | 0.672783 | 0.673152 |
