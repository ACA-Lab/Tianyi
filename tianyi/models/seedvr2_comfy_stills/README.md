# SeedVR2 7B still-image upscaling

```bash
GPU_ID=0 bash tianyi/models/seedvr2_comfy_stills/run.sh \
    --input /outputs/input --output-dir /outputs/restored
```

The folder is processed in filename order, one image per inference pass.
The DiT and VAE stay cached between images, and the seed starts at 42 and
increments once per image. The [author weights](https://huggingface.co/numz/SeedVR2_comfyUI)
are downloaded automatically.
