# pixelSplat on MetaX C500

pixelSplat reconstructs a 3D Gaussian scene from posed images and renders it from new camera views. This setup uses two context images to render three indexed target views at 256 × 256 with the RealEstate10K checkpoint. [Model weights](https://huggingface.co/dylanebert/pixelSplat/tree/f66c00e4f43b7347f61eee8801f19c5a09405d10)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. Put the chunked dataset in the directory mounted as `/outputs`.

```bash
bash tianyi/platforms/MUXI_C500/pixelsplat/run.sh \
    --dataset /outputs/re10k_subset --output-dir /outputs/rendered
```

The [RealEstate10K evaluation](../../../../evaluation/re10k_subset/README.md) downloads the author's test subset and compares 114 rendered views against the original images with PSNR and SSIM.

```bash
python3 -m evaluation.re10k_subset.evaluate_MUXIC500 --model pixelsplat
```
