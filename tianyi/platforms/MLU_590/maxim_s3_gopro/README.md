# MAXIM S-3 GoPro deblurring on MLU590

MAXIM S-3 restores motion-blurred photographs in three stages. This entry takes a 256 × 256 RGB crop and saves the final restoration as an 8-bit PNG. The first run downloads the same Google SavedModel as the A100 entry and caches its ONNX conversion in `HF_HOME`. Convolution, matrix multiplication and resize run on MLU. [Google checkpoint](https://huggingface.co/google/maxim-s3-deblurring-gopro/tree/64f02c9549045d47cd44b2e8b7e5cca8230aaddc)

Put `blurred256.png` in the repository's `outputs/` directory.

```sh
bash tianyi/platforms/MLU_590/maxim_s3_gopro/run.sh --image /outputs/blurred256.png --output /outputs/deblurred.png
```

The evaluation downloads the 100 GoPro test pairs, center-crops each frame to 256 × 256 and reports mean RGB PSNR. [GoPro evaluation](../../../../evaluation/gopro_deblur/README.md)

```sh
python3 evaluation/gopro_deblur/evaluate_MLU590.py --model maxim_s3_gopro
```
