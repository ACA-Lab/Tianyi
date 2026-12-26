# MAXIM S-3 SIDD on MetaX C500

MAXIM removes noise from RGB photos. C500 and A100 load the same public
TensorFlow SavedModel and use its final denoising stage on 256 × 256 inputs
in FP32. [Google MAXIM SIDD SavedModel](https://huggingface.co/google/maxim-s3-denoising-sidd/tree/141a836202bc55ec1a669f85307a560a1b045fb9)

## Inference

Build the shared image and select a card using the [C500 setup](../whitebox_cartoonizer/README.md).

Example input · [bench-noisy.png](../../../models/maxim_s3_sidd/bench-noisy.png)

```sh
bash tianyi/platforms/MUXI_C500/maxim_s3_sidd/run.sh \
  --image /workspace/tianyi/models/maxim_s3_sidd/bench-noisy.png \
  --output /outputs/denoised.png
```

## Evaluation

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model maxim_s3_sidd
```

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) compares 50
denoised outputs with their source images and instructions. The image model
takes only the source image. The Judge uses the instructions when scoring.
The normalized Judge score was **0.440** on C500 and **0.452** on A100.
