# Spectral Forcing JiT-700M on MetaX C500

[Spectral Forcing](https://huggingface.co/weepiess2383/Spectral_Forcing) generates a 256 × 256 image from an ImageNet class label. Both platforms use the first EMA weights and BF16 autocast. The [sampler](../../../models/spectral_forcing_700m/config.json) runs 50 Heun steps with guidance 2.9 over the interval 0.1–1.0.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/spectral_forcing_700m/run.sh \
  --class-labels 207 --seed 42 --output-dir /outputs/spectral_forcing_700m
```

The [ImageNet evaluation](../../../../evaluation/imagenet_class_fid/README.md) compares 100 generated images with 100 class-matched validation photos. It reports Clean-FID and KID.

```sh
python3 -m evaluation.imagenet_class_fid.evaluate_MUXIC500 --model spectral_forcing_700m
```
