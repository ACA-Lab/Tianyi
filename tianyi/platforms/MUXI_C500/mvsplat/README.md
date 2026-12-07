# MVSplat

MVSplat predicts 3D Gaussians from posed context images and uses them to render novel views. The C500 implementation uses the published RealEstate10K checkpoint and the same two-context DTU preset as A100. It rasterizes Gaussians in depth order with PyTorch on C500. [Checkpoint](https://huggingface.co/dylanebert/mvsplat/blob/124fd69083b1207b3ebcc1ba91e5ab673ce60cd1/re10k.ckpt)

Build the shared C500 image and select the assigned render node. Place the posed dataset chunks under the host output directory. Use `--index` to provide a custom scene index. The inference script writes rendered images under `/outputs/mvsplat/dtu/views2`. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/mvsplat/run.sh \
  --dataset /outputs/dtu/dataset --output-dir /outputs/mvsplat
```

The evaluator downloads the public DTU archive, prepares the 25 frozen targets and reports PSNR and SSIM. [Evaluation protocol](../../../../evaluation/mvsplat_dtu/README.md)

```sh
python3 -m evaluation.mvsplat_dtu.evaluate_MUXIC500 --model mvsplat
```
