# MAXIM S-3 GoPro deblurring on MetaX C500

MAXIM restores blurred RGB photographs. C500 and A100 load the same TensorFlow SavedModel, pass RGB pixels scaled to [0, 1], and save the final-stage reconstruction as an 8-bit image. The first run downloads the pinned SavedModel. [Checkpoint](https://huggingface.co/google/maxim-s3-deblurring-gopro/tree/64f02c9549045d47cd44b2e8b7e5cca8230aaddc) · [MAXIM](https://github.com/google-research/maxim)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [bench-blurred.png](../../../models/maxim_s3_gopro/bench-blurred.png)

```sh
bash tianyi/platforms/MUXI_C500/maxim_s3_gopro/run.sh \
  --image /workspace/tianyi/models/maxim_s3_gopro/bench-blurred.png \
  --output /outputs/deblurred.png
```

## Evaluation

```sh
python3 -m evaluation.gopro_deblur.evaluate_MUXIC500 --model maxim_s3_gopro
```

On the same 100 GoPro test crops, the direct SavedModel run scored **29.037932 dB** on C500. The A100 reference scored **29.038282 dB**. [GoPro dataset and scoring](../../../../evaluation/gopro_deblur/README.md)
