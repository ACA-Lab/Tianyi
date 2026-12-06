# MOFA-Video-Hybrid

Animate a 512 × 512 image using the SadTalker landmarks from a 25-frame driver
clip. The launcher uses one A100 in the CUDA 11.7 image and downloads
[MOFA's checkpoints](https://huggingface.co/MyNiuuu/MOFA-Video-Hybrid).

```json
[
  {
    "image": "/outputs/first_frame.png",
    "driver": "/outputs/driver.mp4",
    "output": "/outputs/video.mp4"
  }
]
```

```bash
tianyi/models/mofa_video_hybrid/run.sh --requests /outputs/requests.json
```

See [landmark evaluation](../../../evaluation/mofa_landmarks/) for the 15-clip protocol.
