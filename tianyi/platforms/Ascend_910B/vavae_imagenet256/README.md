# VA-VAE ImageNet 256 on Ascend 910B

Save a 256 × 256 image as `outputs/input.png`. The first run downloads the [checkpoint](https://huggingface.co/hustvl/vavae-imagenet256-f16d32-dinov2).

```bash
bash tianyi/platforms/Ascend_910B/vavae_imagenet256/run.sh --image /outputs/input.png --output /outputs/reconstructed.png
python3 -m evaluation.imagenet_vavae.evaluate_ascend910b
```

Evaluation reconstructs 100 [ImageNet images](https://huggingface.co/datasets/benjamin-paine/imagenet-1k-256x256) and reports FID, KID, MAE, PSNR and SSIM. Inception runs on CPU.
