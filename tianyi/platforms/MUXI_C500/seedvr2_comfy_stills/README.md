# SeedVR2 7B still-image restoration on MetaX C500

SeedVR2 restores fine details in low-resolution still images. This launcher uses the [published FP16 DiT and VAE](https://huggingface.co/numz/SeedVR2_comfyUI/tree/09ced71023636e9bc8cdf9cdecfb2625d1e691e8) and the same SDPA inference settings as A100. It processes files in filename order, one image at a time, with the seed incremented after each image.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example input · [still](../../../models/seedvr2_comfy_stills/still/)

```sh
bash tianyi/platforms/MUXI_C500/seedvr2_comfy_stills/run.sh \
  --input /workspace/tianyi/models/seedvr2_comfy_stills/still \
  --output-dir /outputs/restored --seed 42
```

The [REDS evaluation](../../../../evaluation/reds_seedvr100/README.md) compares 100 restored images with the sharp references and a bicubic upsampling baseline.

```sh
python3 -m evaluation.reds_seedvr100.evaluate_MUXIC500
```
