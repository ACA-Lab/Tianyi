# pixelSplat on Ascend 910B

One NPU runs the encoder. Depth sampling and rendering run on the CPU. The launcher downloads [re10k.ckpt](https://huggingface.co/dylanebert/pixelSplat).

```bash
bash tianyi/platforms/Ascend_910B/pixelsplat/run.sh \
  --dataset /outputs/re10k_subset --output-dir /outputs/pixelsplat
```

The [evaluation](../../../../evaluation/re10k_subset/) downloads the authors’ [RealEstate10K subset](https://github.com/dcharatan/pixelsplat) and scores 114 target views from 38 scenes with PSNR and SSIM.

```bash
python3 -m evaluation.re10k_subset.evaluate_ascend910b --output-dir outputs/pixelsplat
```

[Rasterizer license](../../../../dockerfiles/ascend910b/LGM_RASTER_LICENSE.md)
