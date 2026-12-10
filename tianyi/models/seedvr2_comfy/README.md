# SeedVR2 Video Upscaler 7B

Example input · [road-motion.mp4](road-motion.mp4)

```bash
GPU_ID=0 bash tianyi/models/seedvr2_comfy/run.sh \
    --video /workspace/tianyi/models/seedvr2_comfy/road-motion.mp4 --output-dir /outputs/seedvr2 --resolution 720
```

The standalone NumZ and AInVFX pipeline writes one PNG per video frame.
The DiT and VAE weights are downloaded from the authors' Hugging Face repository.
[Author code](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler) · [Weights](https://huggingface.co/numz/SeedVR2_comfyUI)
