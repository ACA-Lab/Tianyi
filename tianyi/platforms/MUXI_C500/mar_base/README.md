# MAR-Base on MetaX C500

MAR-Base generates a 256 × 256 image from an ImageNet class label. The launcher fetches the sampler, MAR-Base weights and KL-16 autoencoder from the same [Hub revision](https://huggingface.co/jadechoghari/mar/tree/a89a6d383f64d686dd08f5438a706ef48fe44540). As on A100, sampling uses FP16 autocast, 64 masked autoregressive iterations, 100 inner diffusion steps, constant guidance 4 and temperature 1.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/mar_base/run.sh \
  --class-labels 207 --seed 42 --output-dir /outputs/mar_base
```

The [ImageNet evaluation](../../../../evaluation/imagenet_class_fid/README.md) samples 100 classes with seeds 42–141 and uses the matching validation photographs to calculate Clean-FID and KID.

```sh
python3 -m evaluation.imagenet_class_fid.evaluate_MUXIC500 --model mar_base
```
