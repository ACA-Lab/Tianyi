# ImageNet VQGAN f16, 16,384 codes on MLU590

VQGAN maps a 256 × 256 RGB crop to codebook indices and decodes them back into an image. The MLU entry reads the same public Flax checkpoint as A100 and rearranges the convolution weights for Torch. It preserves the Lanczos crop, codebook and final RGB quantization. [Model weights](https://huggingface.co/dalle-mini/vqgan_imagenet_f16_16384/tree/9f990ec03ea054204706013e2176bbb498ebc387)

Example input · [castle.jpg](../../../models/vqgan_imagenet_f16_16384/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/vqgan_imagenet_f16_16384/run.sh \
  --image /workspace/tianyi/models/vqgan_imagenet_f16_16384/castle.jpg \
  --output /outputs/reconstruction.png
```

The evaluation uses the same 100 ImageNet validation images as A100 and reports PSNR, SSIM and paired KID. [Evaluation](../../../../evaluation/imagenet_vq_reconstruction/README.md)

```sh
python3 evaluation/imagenet_vq_reconstruction/evaluate_MLU590.py --model vqgan_imagenet_f16_16384
```
