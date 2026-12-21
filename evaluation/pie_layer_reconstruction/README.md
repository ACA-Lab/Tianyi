# PIE-Bench layer reconstruction

The evaluator downloads 100 original images from
[PIE-Bench++](https://huggingface.co/datasets/UB-CVML-Group/PIE_Bench_pp/tree/734a53b065f9e7140489558c5d0633b241c58b24)
and checks them against the [image list](images.jsonl). Each platform uses
seeds 42–141 and returns four RGBA layers per image.

The scorer composites the layers in order over white and resizes the source
to the same dimensions with Lanczos interpolation. It reports mean absolute
error (MAE), RMSE and PSNR in `metrics.json`. MAE on normalized sRGB values
is the primary metric.

## MetaX C500

Follow the [single-card setup](../../tianyi/platforms/MUXI_C500/qwen_image_layered/README.md#inference).
The default output directory is `outputs/qwen_image_layered/pie100_layers_muxic500`.
Add `--score-only` to recompute metrics from the saved layers.

```sh
python3 -m evaluation.pie_layer_reconstruction.evaluate_MUXIC500 --model qwen_image_layered
```

The independent runs measured MAE of 0.01960381 on C500 and 0.02037254
on A100, an absolute difference of 0.00076873.
