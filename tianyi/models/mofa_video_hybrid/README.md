# MOFA-Video-Hybrid

Animate a 512 × 512 image using the SadTalker landmarks from a 25-frame driver
clip. The launcher uses one A100 in the CUDA 11.7 image and downloads
[MOFA's checkpoints](https://huggingface.co/MyNiuuu/MOFA-Video-Hybrid).

Example inputs · [sample-request.json](sample-request.json) · [portrait.jpg](portrait.jpg) · [portrait-first-25.mp4](portrait-first-25.mp4)

```json
[
  {
    "image": "/workspace/tianyi/models/mofa_video_hybrid/portrait.jpg",
    "driver": "/workspace/tianyi/models/mofa_video_hybrid/portrait-first-25.mp4",
    "output": "/outputs/video.mp4"
  }
]
```

```bash
tianyi/models/mofa_video_hybrid/run.sh --requests /workspace/tianyi/models/mofa_video_hybrid/sample-request.json
```

See [landmark evaluation](../../../evaluation/mofa_landmarks/) for the 15-clip protocol.
