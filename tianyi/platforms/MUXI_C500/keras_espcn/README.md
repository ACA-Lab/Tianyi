# Keras ESPCN on MetaX C500

ESPCN upscales grayscale images by 3×. The C500 and A100 launchers load the same public TensorFlow SavedModel and run its serving signature in FP32. The first run downloads the model. [Checkpoint](https://huggingface.co/keras-io/super-resolution/tree/561bb2feaf7c6f8b15a737525767035f5749420d) · [Author example](https://keras.io/examples/vision/super_resolution_sub_pixel/)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [portrait-gray-128.png](../../../models/keras_espcn/portrait-gray-128.png)

```sh
bash tianyi/platforms/MUXI_C500/keras_espcn/run.sh \
  --image /workspace/tianyi/models/keras_espcn/portrait-gray-128.png \
  --output /outputs/upscaled.png
```

## Evaluation

```sh
python3 -m evaluation.portrait_gray_sr.evaluate_MUXIC500 --model keras_espcn
```

On 96 Commons portrait crops, the direct SavedModel run scored **29.287351 dB** on C500 against **29.287401 dB** on A100. PSNR is measured before rounding the outputs to PNG. [Dataset and scoring](../../../../evaluation/portrait_gray_sr/README.md)
