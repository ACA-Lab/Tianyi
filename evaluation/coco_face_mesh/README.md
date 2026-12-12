# COCO face mesh agreement

The benchmark uses [11 portraits](fixtures.json) from
[COCO val2014](https://cocodataset.org/#download). MediaPipe detected a face
in each source image. Each request uses the original COCO caption and a device
generator seeded with 42 plus the original sample index.

## A100

```sh
python3 -m evaluation.coco_face_mesh.evaluate
```

## MetaX C500

[Set up the C500 image and device](../../tianyi/platforms/MUXI_C500/whitebox_cartoonizer/README.md)
and run from the repository root.

```sh
python3 -m evaluation.coco_face_mesh.evaluate_MUXIC500
```

The command downloads the input photos from COCO, generates one image per
caption and writes per-image F1 and the mean to
`outputs/coco_face_mesh_muxic500/metrics.json`. Use `--score-only` to rescore
the saved images on CPU.

## Metric

MediaPipe extracts one face mesh at 512 × 512 from the source and generated
image. Precision and recall count line pixels within two pixels of the other
mesh. A missing output face scores zero. The score averages F1 over all 11
images. It measures agreement with the same detector used for conditioning.
