# ImageNet VQGAN f16, 16,384 codes

The Flax VQGAN encodes a 256 × 256 Lanczos-fitted RGB image into codebook indices, then decodes the indices into RGB. This is a deterministic image reconstruction task. [Model weights](https://huggingface.co/dalle-mini/vqgan_imagenet_f16_16384/tree/9f990ec03ea054204706013e2176bbb498ebc387) · [Upstream Flax implementation](https://github.com/borisdayma/vqgan-jax/tree/b47cbe67363dee647cabe7564200cac3816cf454)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/vqgan_imagenet_f16_16384/run.sh --image /workspace/tianyi/models/vqgan_imagenet_f16_16384/castle.jpg --output /outputs/reconstruction.png
python3 evaluation/imagenet_vq_reconstruction/evaluate.py --model vqgan_imagenet_f16_16384
```

The recorded run used JAX 0.6.2 and one A100. The archive did not record the Flax version. The image pairs JAX 0.6.2 with Flax 0.10.7. The launcher fetches the two author modules at the pinned revision and adapts their constructor to Transformers 4.51.3. Across 100 ImageNet validation images, mean PSNR was **18.757054 dB**, mean SSIM was **0.441634**, and paired KID was **0.017311**. [Evaluation](../../../evaluation/imagenet_vq_reconstruction/README.md)
