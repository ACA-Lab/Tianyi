# RealEstate10K subset

```sh
python3 evaluation/re10k_subset/evaluate.py --model pixelsplat
```

The evaluator downloads pixelSplat's public subset and extracts its three test chunks. The author's view index specifies two context images and three target images for 38 of the 41 scenes. The remaining three scenes have null entries. The recorded run limited testing to 41 batches and produced 114 target views. [Dataset](https://drive.google.com/drive/folders/1joiezNCyQK2BvWMnfwHJpm2V77c7iYGe) · [View index](https://github.com/dcharatan/pixelsplat/blob/59d420a409cd0f059366808a9f956001536b55f1/assets/evaluation_index_re10k.json)

For each view, the scorer resizes the original RGB frame to the rendered resolution with bicubic interpolation and scales both images to [0, 1]. It computes PSNR from RGB mean squared error and Gaussian-weighted SSIM with an 11-pixel window. The final metrics average the 114 per-view values. Rendered views, individual scores in `views.jsonl`, and averages in `metrics.json` are under `outputs/pixelsplat/re10k_subset/`.

## MetaX C500

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated card's render node. The evaluator downloads the same test subset and uses the same view index and scorer.

```sh
python3 evaluation/re10k_subset/evaluate_MUXIC500.py --model pixelsplat
```

The default output directory is `outputs/pixelsplat/re10k_subset_muxic500/`. [C500 inference and setup](../../tianyi/platforms/MUXI_C500/pixelsplat/README.md)
