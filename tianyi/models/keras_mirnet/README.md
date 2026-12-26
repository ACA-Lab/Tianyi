# Keras MIRNet low-light enhancement

The native-resolution RGB source is divided by 255 and passed to the TensorFlow v1 session. The runner resolves input `input_1` and output `add_171` from the SavedModel signature, multiplies the result by 255 and clips to [0, 255] before converting to uint8. [Author implementation](https://keras.io/examples/vision/mirnet/) · [Frozen checkpoint](https://huggingface.co/keras-io/lowlight-enhance-mirnet/tree/72a44b6c62f0a9dc46ca3eafae6489aa05a08172)

Example input · [night-cabin.png](night-cabin.png)

```sh
bash tianyi/models/keras_mirnet/run.sh \
  --image /workspace/tianyi/models/keras_mirnet/night-cabin.png \
  --prompt 'Brighten the cabin at night.' \
  --seed 42 --output /outputs/result.png
```

The shared launcher requires a prompt. This model uses only the image inputs.

## Evaluation

```sh
python3 -m evaluation.timir_lowlight.evaluate --model keras_mirnet
```

Run `M001005-edit-06` enhanced the 50 fixed TIMIR low-light photographs on one A100. The model takes an image alone. ImgEdit Judge scored each result under the shared low-light enhancement instruction, giving **1.88/5 (0.376)** with zero rubric-order violations. [TIMIR protocol](../../../evaluation/timir_lowlight/README.md)
