# Keras ESPCN on MLU590

ESPCN upscales grayscale images by a factor of three. The runner reads the four convolutions from the [original Keras checkpoint](https://huggingface.co/keras-io/super-resolution/tree/561bb2feaf7c6f8b15a737525767035f5749420d) and runs them in FP32 on MLU590.

Example input · [portrait-gray-128.png](../../../models/keras_espcn/portrait-gray-128.png)

```sh
bash tianyi/platforms/MLU_590/keras_espcn/run.sh \
  --image /workspace/tianyi/models/keras_espcn/portrait-gray-128.png \
  --output /outputs/upscaled.png
```

```sh
python3 evaluation/portrait_gray_sr/evaluate_MLU590.py --model keras_espcn
```

The evaluator computes PSNR on the floating-point output for the same 96 grayscale portraits as A100. [Dataset and metric](../../../../evaluation/portrait_gray_sr/README.md)
