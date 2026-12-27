# MVSplat on Ascend 910B

The encoder runs on one NPU. Camera inversion, Gaussian conversion and rendering run on the CPU. The launcher downloads the [RealEstate10K checkpoint](https://huggingface.co/dylanebert/mvsplat).

```bash
bash tianyi/platforms/Ascend_910B/mvsplat/run.sh \
  --dataset /outputs/dtu/dataset --output-dir /outputs/mvsplat
```

The [25-view evaluation](../../../../evaluation/mvsplat_dtu/) builds the input chunk from [DTU](https://huggingface.co/datasets/saic3d/dtu_training) and reports PSNR and SSIM.

```bash
python3 -m evaluation.mvsplat_dtu.evaluate_ascend910b --output-dir outputs/dtu
```

[Rasterizer license](../../../../dockerfiles/ascend910b/LGM_RASTER_LICENSE.md)
