# Real-ESRGAN General x4v3 (PyTorch) on MLU590

This model upsamples RGB images by a factor of four. It runs the [FP32 SRVGGNetCompact checkpoint](https://huggingface.co/swbsong/RealESRGAN/tree/550638409c7c75a8bdae46303b7798c5a73b8bcd) with PReLU blocks and a nearest-neighbor residual.

```sh
bash tianyi/platforms/MLU_590/realesrgan_general_x4v3_pytorch/run.sh --image /outputs/input.png --output /outputs/upscaled.png
```

```sh
python3 evaluation/div2k_center_sr/evaluate_MLU590.py --model realesrgan_general_x4v3_pytorch
```

The evaluator reports full-frame RGB PSNR on 100 central 256 × 256 crops from the DIV2K validation set. [Dataset and metric](../../../../evaluation/div2k_center_sr/README.md)
