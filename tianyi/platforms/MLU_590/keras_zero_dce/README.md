# Keras Zero-DCE on MLU590

Zero-DCE predicts eight curves that adjust an RGB image's exposure.
The launcher reads the published TensorFlow checkpoint and runs its seven
convolution layers and curve updates with FP32 on MLU590.
[Author example](https://keras.io/examples/vision/zero_dce/) · [Checkpoint](https://huggingface.co/keras-io/low-light-image-enhancement/tree/eb992d12eca55d932541b1c59f1e735718f41179)

## Inference

```sh
bash tianyi/platforms/MLU_590/keras_zero_dce/run.sh --image /outputs/low.png --output /outputs/enhanced.png
```

## Evaluation

```sh
python3 evaluation/lol_eval15/evaluate_MLU590.py --model keras_zero_dce
```

The evaluator downloads LOL v1, resizes the 15 test pairs to 256 × 256
with bilinear sampling and reports mean RGB PSNR.
[Dataset archive](https://huggingface.co/keras-io/low-light-image-enhancement/blob/eb992d12eca55d932541b1c59f1e735718f41179/lol_dataset.zip)
