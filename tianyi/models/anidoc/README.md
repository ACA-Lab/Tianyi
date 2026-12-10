# AniDoc

AniDoc animates a reference drawing from a driving clip. This entry uses the author's line-art extraction, point matching and tracking on a single A100. It produces 14 frames at 512 × 320 and exports the video at 6 fps. [Upstream code](https://github.com/yihao-meng/AniDoc) · [Checkpoint](https://huggingface.co/Yhmeng1106/anidoc)

Place a reference image and an MP4 clip under `outputs/`.

Example inputs · [avatar.png](avatar.png) · [avatar-line-motion.mp4](avatar-line-motion.mp4)

```bash
GPU_ID=0 tianyi/models/anidoc/run.sh \
  --reference /workspace/tianyi/models/anidoc/avatar.png --control /workspace/tianyi/models/anidoc/avatar-line-motion.mp4 \
  --output-dir /outputs/anidoc
```

The launcher uses the shared CUDA 12.4 image. Inference downloads the published checkpoints and writes the MP4, GIF, and associated images.
