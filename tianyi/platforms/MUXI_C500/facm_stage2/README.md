# FACM stage 2 on MetaX C500

FACM generates a 256 × 256 image from an ImageNet class label. The launcher uses the [100-epoch EMA checkpoint, VA-VAE and latent statistics](https://huggingface.co/Peterande/FACM/tree/b7b5fee6d3f43347883d0fe6f9f357e3068375b8). Its FP32 inference uses TF32 and the author's two-step consistency sampler with guidance 1 and a lower guidance bound of 0.125, matching A100.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/facm_stage2/run.sh \
  --class-labels 207 --seed 42 --output-dir /outputs/facm_stage2
```

The [ImageNet evaluation](../../../../evaluation/imagenet_class_fid/README.md) samples 100 classes and reports Clean-FID and KID against matching validation photographs.

```sh
python3 -m evaluation.imagenet_class_fid.evaluate_MUXIC500 --model facm_stage2
```
