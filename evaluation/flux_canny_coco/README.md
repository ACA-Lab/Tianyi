# COCO Canny edge agreement

The benchmark ranks COCO validation image IDs by the SHA-256 of `M000219-COCO-val2014-v1:<image_id>` and takes the first 100. Each request uses its lowest-ID caption and seed 42 plus its position. The evaluator downloads the original JPEG, resizes it to 1024 × 1024 with Lanczos and applies OpenCV Canny to the three RGB channels at thresholds 50 and 200. [COCO 2014](https://cocodataset.org/#download)

For scoring, Canny processes the generated image in grayscale at the same thresholds. Precision counts generated edges within three pixels of a control edge. Recall counts control edges within three pixels of a generated edge. Both use a square 7 × 7 neighborhood. The reported metric averages the 100 per-image F1 scores.

```sh
python3 evaluation/flux_canny_coco/evaluate.py --model flux_1_canny_dev
```

On C500, build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. Both launchers use the same captions, edge maps, sampling parameters and OpenCV scorer. [C500 image](../../dockerfiles/Dockerfile_MUXIC500)

```sh
python3 -m evaluation.flux_canny_coco.evaluate_MUXIC500 --model flux_1_canny_dev
```

The C500 run saves `samples.csv` and `metrics.json` in `outputs/flux_1_canny_dev/flux_canny_coco_muxic500/`.
