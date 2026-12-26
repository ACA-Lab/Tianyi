# Keras Zero-DCE low-light enhancement

The TensorFlow SavedModel returns 24 curve-map channels for a native-resolution RGB input divided by 255. The runner splits them into eight RGB curves and applies the author’s update `x = x + r * (x² − x)` in order. The output is multiplied by 255 and cast directly to uint8. [Author implementation](https://keras.io/examples/vision/zero_dce/) · [Frozen checkpoint](https://huggingface.co/keras-io/low-light-image-enhancement/tree/eb992d12eca55d932541b1c59f1e735718f41179)

Example input · [night-cabin.png](night-cabin.png)

```sh
bash tianyi/models/keras_zero_dce/run.sh \
  --image /workspace/tianyi/models/keras_zero_dce/night-cabin.png \
  --prompt 'Brighten the cabin at night.' \
  --seed 42 --output /outputs/result.png
```

The shared launcher requires a prompt. This model uses only the image inputs.

## Evaluation

```sh
python3 -m evaluation.timir_lowlight.evaluate --model keras_zero_dce
```

Run `M001004-edit-04` enhanced the 50 fixed TIMIR low-light photographs on one A100. The model takes an image alone. ImgEdit Judge scored each result under the shared low-light enhancement instruction, giving **1.92/5 (0.384)** with zero rubric-order violations. [TIMIR protocol](../../../evaluation/timir_lowlight/README.md)
