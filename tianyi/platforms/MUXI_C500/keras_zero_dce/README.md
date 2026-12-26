# Keras Zero-DCE on MetaX C500

Zero-DCE enhances low-light photographs by estimating eight brightness curves per pixel. The launcher reads weights from the same [Keras SavedModel](https://huggingface.co/keras-io/low-light-image-enhancement/tree/eb992d12eca55d932541b1c59f1e735718f41179) as A100 and runs the original-resolution RGB image through the FP32 graph on C500.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`.

Example input · [night-cabin.png](../../../models/keras_zero_dce/night-cabin.png)

```sh
tianyi/platforms/MUXI_C500/keras_zero_dce/run.sh \
  --image /workspace/tianyi/models/keras_zero_dce/night-cabin.png \
  --output /outputs/enhanced.png
```

The [TIMIR evaluation](../../../../evaluation/timir_lowlight/README.md) downloads the same 50 original JPEGs as A100 and scores the enhancements with ImgEdit Judge.

```sh
python3 -m evaluation.timir_lowlight.evaluate_MUXIC500 --model keras_zero_dce
```
