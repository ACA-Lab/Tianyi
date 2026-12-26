# Zero-DCE on Ascend 910B

Save a low-light photo as `outputs/input.jpg`. The runner uses the [Keras weights](https://huggingface.co/keras-io/low-light-image-enhancement) at the original image resolution.

```bash
bash tianyi/platforms/Ascend_910B/keras_zero_dce/run.sh --image /outputs/input.jpg --output /outputs/enhanced.png
python3 -m evaluation.timir_lowlight.evaluate_ascend910b --model keras_zero_dce
```

Evaluation downloads the [TIMIR dataset](https://data.mendeley.com/datasets/3jhhtc57t5/1) and scores 50 photographs with ImgEdit Judge.
