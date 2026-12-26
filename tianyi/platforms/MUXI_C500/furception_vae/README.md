# Furception VAE on MetaX C500

Furception VAE encodes an RGB image to the posterior mode and decodes it in FP32. Both platforms use the same checkpoint. Input width and height must be multiples of eight. [Model weights](https://huggingface.co/RedRocket/furception_vae/tree/cccb6c61024f265667b2eb90b036d79c935d552e)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), set `MUXI_RENDER_DEVICE` to the allocated render node, and put `input.png` in the directory mounted as `/outputs`.

```sh
bash tianyi/platforms/MUXI_C500/furception_vae/run.sh \
  --image /outputs/input.png --output /outputs/reconstruction.png
```

The [Set14 evaluation](../../../../evaluation/set14_vae/README.md) compares 14 center-crop reconstructions with the original RGB images using PSNR and SSIM.

```sh
python3 -m evaluation.set14_vae.evaluate_MUXIC500 --model furception_vae
```
