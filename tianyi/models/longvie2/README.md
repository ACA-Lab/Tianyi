# LongVie2

LongVie2 generates a clip from a start image, a depth video and a motion
pointmap. The launcher uses one A100 and downloads the model and Wan base weights
from Hugging Face.

Each request supplies a prompt, an image, two 81-frame control videos, a seed and
the output path.

```json
[
  {
    "prompt": "A colored sphere rolls across a gray floor.",
    "image": "/outputs/first.png",
    "depth": "/outputs/depth.mp4",
    "track": "/outputs/track.mp4",
    "seed": 42,
    "output": "/outputs/result.mp4"
  }
]
```

```bash
tianyi/models/longvie2/run.sh --requests /outputs/requests.json
```

[Model](https://huggingface.co/Vchitect/LongVie2) · [MOVi-A evaluation](../../../evaluation/movi_longvie2/)
