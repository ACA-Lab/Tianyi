# Keras MIRNet on MLU590

MIRNet restores low-light RGB images with a multi-resolution convolutional
network. The launcher exports the pinned Keras SavedModel to ONNX when it
starts. PyTorch runs the model in FP32 on MLU590, including the original
TensorFlow nearest-neighbor resize.
[Author example](https://keras.io/examples/vision/mirnet/) · [Checkpoint](https://huggingface.co/keras-io/lowlight-enhance-mirnet/tree/72a44b6c62f0a9dc46ca3eafae6489aa05a08172)

## Inference

Example input · [night-cabin.png](../../../models/keras_mirnet/night-cabin.png)

```sh
bash tianyi/platforms/MLU_590/keras_mirnet/run.sh \
  --image /workspace/tianyi/models/keras_mirnet/night-cabin.png \
  --output /outputs/enhanced.png
```

## Evaluation

[TIMIR v1](../../../../evaluation/timir_lowlight/README.md) uses 50 low-light
photographs at their original resolution. ImgEdit Judge compares each result
with its input. The final score is the mean rating divided by five.

```sh
python3 evaluation/timir_lowlight/evaluate_MLU590.py --model keras_mirnet
```

If Mendeley returns HTTP 403, download the [TIMIR v1 archive](https://data.mendeley.com/public-api/zip/3jhhtc57t5/download/1).
Save the enclosed `Dataset - TIMIR.zip` as
`${HF_HOME:-$HOME/.cache/huggingface}/torch/hub/timir-v1-296dd75d.zip`.
