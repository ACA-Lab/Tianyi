# Keras ESPCN

The Keras sub-pixel CNN upscales grayscale images by 3×. It loads the SavedModel's serving signature in a TensorFlow session and clips its floating-point output to [0, 1]. [Author example](https://keras.io/examples/vision/super_resolution_sub_pixel/) · [Checkpoint](https://huggingface.co/keras-io/super-resolution/tree/561bb2feaf7c6f8b15a737525767035f5749420d)

Example input · [portrait-gray-128.png](portrait-gray-128.png)

```sh
bash tianyi/models/keras_espcn/run.sh --image /workspace/tianyi/models/keras_espcn/portrait-gray-128.png --output /outputs/keras_espcn.png
python3 evaluation/portrait_gray_sr/evaluate.py --model keras_espcn
```

Run `M001006-commons-x3-20261107` scored 96 portraits on one A100. Mean grayscale PSNR before rounding was **29.287401 dB**. [Evaluation](../../../evaluation/portrait_gray_sr/README.md)
