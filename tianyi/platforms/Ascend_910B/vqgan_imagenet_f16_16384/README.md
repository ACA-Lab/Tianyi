# ImageNet VQGAN f16 16384 on Ascend 910B

Save a 256 × 256 image as `outputs/input.png`. The first run downloads the [checkpoint](https://huggingface.co/dalle-mini/vqgan_imagenet_f16_16384).

```bash
bash tianyi/platforms/Ascend_910B/vqgan_imagenet_f16_16384/run.sh --image /outputs/input.png --output /outputs/reconstructed.png
python3 -m evaluation.imagenet_vq_reconstruction.evaluate_ascend910b
```

Evaluation reconstructs 100 [ImageNet images](https://huggingface.co/datasets/CVPROJ25/imagenet_test_original_subset_1000_balanced) and reports MSE, PSNR, SSIM and paired KID. Inception runs on CPU.
