# SiT-ReDi XL/2 on MetaX C500

SiT-ReDi XL/2 generates a 256 × 256 image from an ImageNet class label. As on A100, it uses FP32 with TF32 enabled, 30 Euler SDE steps, sigma diffusion and guidance 2.4. The launcher fetches the [author's sampler](https://github.com/zelaki/ReDi/tree/58c65a8b8efdd613e8174c2ea924e89c953732ca), the [EMA checkpoint](https://huggingface.co/zelaki/SiT-ReDi-XL-2/tree/da108b5edb820ef0eed653770b381e0582004b82) and the [Stable Diffusion VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/31f26fdeee1355a5c34592e401dd41e45d25a493).

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/sit_redi_xl2/run.sh \
  --class-labels 207 --seed 42 --output-dir /outputs/sit_redi_xl2
```

The [ImageNet evaluation](../../../../evaluation/imagenet_class_fid/README.md) compares 100 class-conditioned samples with their matching validation photographs using Clean-FID and KID.

```sh
python3 -m evaluation.imagenet_class_fid.evaluate_MUXIC500 --model sit_redi_xl2
```
