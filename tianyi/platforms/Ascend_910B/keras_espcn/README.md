# Keras ESPCN on Ascend 910B

Save a photo as `outputs/input.jpg`. The first run downloads the [weights](https://huggingface.co/keras-io/super-resolution).

```bash
bash tianyi/platforms/Ascend_910B/keras_espcn/run.sh --image /outputs/input.jpg --output /outputs/upscaled.png
python3 -m evaluation.portrait_gray_sr.evaluate_ascend910b --model keras_espcn
```

Evaluation downloads 96 [Wikimedia Commons portraits](../../../../evaluation/commons_portraits/) and measures grayscale PSNR before rounding the 3× output.
