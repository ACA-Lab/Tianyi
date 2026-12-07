# DIV2K super-resolution

```sh
python3 evaluation/div2k_sr/evaluate.py --model swin2sr_classical_x2
```

The evaluator uses all 100 high-resolution validation images, IDs 0801 through 0900. For the 2× checkpoints, Pillow downsamples each RGB original by exactly half with bicubic interpolation. The 4× checkpoint uses the released Track 1 bicubic LR images. The official archives download to the Torch cache. DIV2K permits academic research use. [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/)

Each reconstruction is rounded to 8-bit RGB. Metrics exclude a border equal to the upscale factor. PSNR uses peak 255 and averages the per-image values in dB. RGB SSIM uses an 11 × 11 Gaussian window with sigma 1.5. Results include the 100 reconstructed PNGs, per-image scores and both means.

## MetaX C500

Build the shared C500 image and select a render node. The C500 entry point runs the same DIV2K evaluator as A100. Results are written to `outputs/<model>/div2k-sr-muxic500/` by default. [C500 setup](../../tianyi/platforms/MUXI_C500/whitebox_cartoonizer/README.md)

```sh
python3 -m evaluation.div2k_sr.evaluate_MUXIC500 --model swin2sr_classical_x2
python3 -m evaluation.div2k_sr.evaluate_MUXIC500 --model swin2sr_lightweight_x2
python3 -m evaluation.div2k_sr.evaluate_MUXIC500 --model swin2sr_realworld_x4
```
