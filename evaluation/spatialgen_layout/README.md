# SpatialGen layout PSNR

The 2025 SpatialGen test set provides semantic layouts and paired RGB images. The historical run uses scene 00000, frame 0 as a single-image proxy for the layout-to-RGB task. Multiple visual appearances can satisfy the same layout. PSNR measures pixel agreement and the training overlap for this case is unknown. [SpatialGen test set](https://huggingface.co/datasets/manycore-research/SpatialGen-Testset/tree/ccd2531318107e233b66fde986904d55cda4c950)

```bash
python3 evaluation/spatialgen_layout/evaluate.py
```

The evaluation image downloads and caches `scenes.zip` on first use. It compares the generated 512 × 512 RGB image against the paired RGB frame resized to 512 × 512. PSNR in dB is computed on RGB values in [0, 1]. Outputs and `metrics.json` go to `outputs/flux_1_layout_controlnet/`.

## MetaX C500

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. This entry point uses the same layout, reference image, prompt and seed as A100.

~~~sh
python3 -m evaluation.spatialgen_layout.evaluate_MUXIC500
~~~
