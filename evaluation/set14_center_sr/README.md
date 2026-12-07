# Set14 center-patch super-resolution

```sh
python3 evaluation/set14_center_sr/evaluate.py --model apisr_grl_gan_x4_onnx
```

On MetaX C500, set `MUXI_RENDER_DEVICE` and run the same center-patch benchmark with the C500 inference module.

```sh
python3 -m evaluation.set14_center_sr.evaluate_MUXIC500 --model apisr_grl_gan_x4_onnx
```

For each of the 14 bicubic 4× pairs, take the center 64 × 64 low-resolution patch and the matching high-resolution region. The `comic` low-resolution image is 62 pixels wide. Its last column is repeated twice to fit the generator, and the eight corresponding output columns are discarded before scoring. [Set14 archive and terms](https://huggingface.co/datasets/eugenesiow/Set14/tree/5afcf80d267dba61cdfa9a32b1a6fe4cca57b6d7)

The evaluator removes four high-resolution pixels from each edge and computes PSNR on BT.601 studio-range luminance, luminance SSIM with an 11 × 11 Gaussian window (sigma 1.5), and RGB PSNR. It writes one cropped reconstruction and one score record per source image, plus the unweighted mean of each metric.
