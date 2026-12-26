# Keras Zero-DCE on MLU590

Zero-DCE predicts eight curves that adjust an RGB image's exposure.
The launcher reads the published TensorFlow checkpoint and runs its seven
convolution layers and curve updates with FP32 on MLU590.
[Author example](https://keras.io/examples/vision/zero_dce/) · [Checkpoint](https://huggingface.co/keras-io/low-light-image-enhancement/tree/eb992d12eca55d932541b1c59f1e735718f41179)

## Inference

Example input · [night-cabin.png](../../../models/keras_zero_dce/night-cabin.png)

```sh
bash tianyi/platforms/MLU_590/keras_zero_dce/run.sh \
  --image /workspace/tianyi/models/keras_zero_dce/night-cabin.png \
  --output /outputs/enhanced.png
```

## Evaluation

[TIMIR v1](../../../../evaluation/timir_lowlight/README.md) uses 50 low-light
photographs at their original resolution. ImgEdit Judge compares each result
with its input. The final score is the mean rating divided by five.

```sh
python3 evaluation/timir_lowlight/evaluate_MLU590.py --model keras_zero_dce
```

If Mendeley returns HTTP 403, download the [TIMIR v1 archive](https://data.mendeley.com/public-api/zip/3jhhtc57t5/download/1).
Save the enclosed `Dataset - TIMIR.zip` as
`${HF_HOME:-$HOME/.cache/huggingface}/torch/hub/timir-v1-296dd75d.zip`.
