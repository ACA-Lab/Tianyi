# ImageDream on MLU590

[ImageDream](https://github.com/ByteDance/ImageDream) generates four views of an
object from a single image and a prompt. This entry uses the authors'
[pixel-conditioned checkpoint](https://huggingface.co/Peng-Wang/ImageDream/tree/4d59c6ca38f1151400126b8c7a033830d05e66ef)
and [OpenCLIP ViT-H/14](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K/tree/1c2b8495b28150b8a4922ee1c8edee224c284c0c).
Both download from Hugging Face on first use.

## Inference

The seed determines the grey background
behind the object. The [A100 settings](../../../models/imagedream/config.json)
use 20 DDIM steps, guidance 5 and FP16 autocast.

Example input · [object.png](../../../models/imagedream/object.png)

```bash
bash tianyi/platforms/MLU_590/imagedream_pixel/run.sh \
  --image /workspace/tianyi/models/imagedream/object.png \
  --prompt 'A ceramic mug' \
  --seed 42 --output-dir /outputs/imagedream_pixel
```

The output folder contains the composited input (`condition.png`) and four
256 × 256 views (`00.png` to `03.png`).

## Evaluation

```bash
python3 evaluation/imagedream_sdxl/evaluate_MLU590.py --model imagedream_pixel
```

The evaluation downloads [two published examples](https://huggingface.co/datasets/Peng-Wang/ImageDream/tree/2768890ce2e055504ca68bb84c4a400ce40c9f76/Tab1Results/diffuse/sd-xl)
and compares each generated view with its composited input using CLIP ViT-L/14
on MLU. The mean cosine similarity measures visual resemblance. It does not
measure 3D geometry. Scores go to
`outputs/imagedream_pixel/imagedream_sdxl-mlu590/metrics.json`.
