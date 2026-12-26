# DIV2K 4× patch evaluation

```sh
python3 evaluation/div2k_grid_sr/evaluate.py --model qai_realesrgan_x4plus
```

The 100 official DIV2K validation images and their bicubic 4× inputs form 900 aligned pairs. In each low-resolution image, 128 × 128 crops are placed at the start, middle and end of both axes. The reference is the corresponding 512 × 512 high-resolution region. DIV2K permits academic research use. [Dataset](https://data.vision.ee.ethz.ch/cvl/DIV2K/)

Generation uses the model's ONNX runtime. The Python 3.10 scorer reads the saved 8-bit RGB outputs, removes 16 pixels from each edge, then measures PSNR and SSIM per patch. PSNR uses float64 RGB MSE and peak 255. SSIM uses a separable float32 Gaussian window of 11 × 11 pixels with sigma 1.5. Each patch contributes equally to both reported means.

## MetaX C500

Build the shared image and allocate a C500 render node. Both platforms use the same 900 patches and scorer. The C500 launcher runs inference on the card and scoring on the CPU. [Real-ESRGAN x4plus inference](../../tianyi/platforms/MUXI_C500/qai_realesrgan_x4plus/README.md)

```sh
python3 -m evaluation.div2k_grid_sr.evaluate_MUXIC500 --model qai_realesrgan_x4plus
```
