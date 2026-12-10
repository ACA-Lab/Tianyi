# MAXIM S-3 GoPro deblurring

This entry uses Google's TensorFlow SavedModel for three-stage MAXIM. The runner passes RGB values in [0, 1] to `input_1`, takes the final restoration from `tf.__operators__.add_395`, then clips and rounds to 8-bit RGB. [TensorFlow checkpoint](https://huggingface.co/google/maxim-s3-deblurring-gopro/tree/64f02c9549045d47cd44b2e8b7e5cca8230aaddc) · [MAXIM](https://github.com/google-research/maxim)

Example input · [bench-blurred.png](bench-blurred.png)

```sh
bash tianyi/models/maxim_s3_gopro/run.sh --image /workspace/tianyi/models/maxim_s3_gopro/bench-blurred.png --output /outputs/deblurred.png
python3 evaluation/gopro_deblur/evaluate.py --model maxim_s3_gopro
```

Run `M000748-gopro-test-20261107` scored 100 paired 256 × 256 crops on one A100 with TensorFlow 2.17.1. Mean RGB PSNR was **29.038282 dB**. [Evaluation](../../../evaluation/gopro_deblur/README.md)
