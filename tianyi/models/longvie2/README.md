# LongVie2

LongVie2 generates a clip from a start image, a depth video and a motion
pointmap. The launcher uses one A100 and downloads the model and Wan base weights
from Hugging Face.

Each request supplies a prompt, an image, two 81-frame control videos, a seed and
the output path.

Example inputs · [sample-motion.json](sample-motion.json) · [sphere-start.png](sphere-start.png) · [sphere-depth.mp4](sphere-depth.mp4) · [sphere-tracks.mp4](sphere-tracks.mp4)

```json
[
  {
    "prompt": "A colored sphere rolls across a gray floor.",
    "image": "/workspace/tianyi/models/longvie2/sphere-start.png",
    "depth": "/workspace/tianyi/models/longvie2/sphere-depth.mp4",
    "track": "/workspace/tianyi/models/longvie2/sphere-tracks.mp4",
    "seed": 42,
    "output": "/outputs/result.mp4"
  }
]
```

```bash
tianyi/models/longvie2/run.sh --requests /workspace/tianyi/models/longvie2/sample-motion.json
```

[Model](https://huggingface.co/Vchitect/LongVie2) · [MOVi-A evaluation](../../../evaluation/movi_longvie2/)
