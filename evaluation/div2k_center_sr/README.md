# DIV2K center-crop super-resolution

```sh
python3 evaluation/div2k_center_sr/evaluate.py --model realesrgan_general_x4v3_pytorch
```

The evaluator uses all validation images from 0801 to 0900. Each 256 × 256 center crop is converted to RGB and bicubically downsampled with Pillow to 64 × 64. The official high-resolution ZIP is cached on first use. DIV2K permits academic research use. [DIV2K dataset](https://data.vision.ee.ethz.ch/cvl/DIV2K/)

Scoring compares the rounded 8-bit reconstruction and reference across the full crop, using float32 RGB values divided by 255. The evaluator writes 100 PNGs, per-image MSE and PSNR, and the arithmetic mean of the 100 PSNR values in dB.

## MetaX C500

Build the shared C500 image and select a render node. The launcher runs the same evaluator and writes results to `outputs/<model>/div2k-center-sr-muxic500/` by default. [C500 setup](../../tianyi/platforms/MUXI_C500/whitebox_cartoonizer/README.md)

```sh
python3 -m evaluation.div2k_center_sr.evaluate_MUXIC500 --model realesrgan_general_x4v3_pytorch
```
