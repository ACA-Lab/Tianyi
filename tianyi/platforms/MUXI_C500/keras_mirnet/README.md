# Keras MIRNet on MetaX C500

[MIRNet](https://keras.io/examples/vision/mirnet/) enhances low-light
photographs at their original resolution. C500 uses the [A100 runner](../../../models/keras_mirnet/infer.py)
to load the published TensorFlow SavedModel and process RGB pixels in FP32.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. Place a dark
photograph in `outputs/` and run from the repository root. The first run
downloads the [SavedModel](https://huggingface.co/keras-io/lowlight-enhance-mirnet)
from Hugging Face.

```sh
tianyi/platforms/MUXI_C500/keras_mirnet/run.sh \
  --image /outputs/dark.jpg --output /outputs/enhanced.png
```

## Evaluation

Run the [TIMIR evaluation](../../../../evaluation/timir_lowlight/README.md)
to enhance 50 photographs. ImgEdit Judge compares each result with the
original photograph under the same low-light enhancement instruction.

```sh
python3 -m evaluation.timir_lowlight.evaluate_MUXIC500 --model keras_mirnet
```
