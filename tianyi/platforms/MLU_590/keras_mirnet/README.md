# Keras MIRNet on MLU590

MIRNet restores low-light RGB images with a multi-resolution convolutional
network. The launcher exports the pinned Keras SavedModel to ONNX when it
starts. PyTorch runs the model in FP32 on MLU590, including the original
TensorFlow nearest-neighbor resize.
[Author example](https://keras.io/examples/vision/mirnet/) · [Checkpoint](https://huggingface.co/keras-io/lowlight-enhance-mirnet/tree/72a44b6c62f0a9dc46ca3eafae6489aa05a08172)

## Inference

```sh
bash tianyi/platforms/MLU_590/keras_mirnet/run.sh --image /outputs/low.png --output /outputs/enhanced.png
```

## Evaluation

```sh
python3 evaluation/lol_eval15/evaluate_MLU590.py --model keras_mirnet
```

Evaluation reports the mean RGB PSNR on the 15 LOL test pairs after 256 × 256
bilinear resizing.
[Dataset archive](https://huggingface.co/keras-io/low-light-image-enhancement/blob/eb992d12eca55d932541b1c59f1e735718f41179/lol_dataset.zip)
