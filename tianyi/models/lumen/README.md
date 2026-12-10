# Lumen

Relight a video using a time-aligned foreground mask and a text prompt. The CUDA 12.4 image supplies Lumen's DiffSynth pipeline. The script downloads the Lumen transformer and the Wan VAE, text encoder and image encoder from Hugging Face. [Author code](https://github.com/Kunbyte-AI/Lumen/tree/e0334509001d99f8e1ebdf7743640c1627e45c7e) · [Lumen weights](https://huggingface.co/Kunbyte/Lumen/tree/988e9dd6b7d0d4ccad2caf71aabe85659b227cab) · [Wan components](https://huggingface.co/alibaba-pai/Wan2.1-Fun-1.3B-Control/tree/ce96ebd52b1134d2c8a903ceb491ab27aa1e5b7c)

Example inputs · [mug-motion.mp4](mug-motion.mp4) · [mug-motion-mask.mp4](mug-motion-mask.mp4)

```bash
GPU_ID=0 tianyi/models/lumen/run.sh \
  --video /workspace/tianyi/models/lumen/mug-motion.mp4 --mask /workspace/tianyi/models/lumen/mug-motion-mask.mp4 \
  --prompt '柔和的日光照亮桌上的杯子' \
  --output /outputs/relit.mp4
```

One A100 generates 49 frames with 50 steps. The MP4 places the sampled source on the left and the relit result on the right. See the [evaluation](../../../evaluation/lumen_relighting/) for the archived author example.
