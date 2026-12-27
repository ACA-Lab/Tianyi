# Virtual KITTI 2 future-frame evaluation

Vista uses frame 0 of 15 fixed Camera_0 sequences and predicts frames 1–24.
The evaluation center-crops and resizes the reference to 768 × 384, then
averages RGB PSNR and SSIM equally by sequence. The archived mean PSNR
was 14.8013 dB on C500 and 14.6471 dB on A100.
[Official Virtual KITTI 2 dataset](https://europe.naverlabs.com/proxy-virtual-worlds-vkitti-2/)

```sh
python3 -m evaluation.vkitti2_future.evaluate
```

Build the shared image and select a C500 render node.
[C500 inference](../../tianyi/platforms/MUXI_C500/vista/README.md)

```sh
python3 -m evaluation.vkitti2_future.evaluate_MUXIC500
```

[Ascend 910B inference](../../tianyi/platforms/Ascend_910B/vista/README.md)

```sh
python3 -m evaluation.vkitti2_future.evaluate_ascend910b
```
