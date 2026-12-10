# ImageDream

[ImageDream](https://github.com/bytedance/ImageDream) generates four 256 × 256 views from an image and a text prompt. This entry point uses the authors' pixel-conditioned checkpoint, 20 DDIM steps, guidance 5 and one A100. The seed controls grey background compositing when the input has alpha.

Example input · [object.png](object.png)

```bash
tianyi/models/imagedream/run.sh \
  --image /workspace/tianyi/models/imagedream/object.png --prompt "A ceramic mug"

python -m evaluation.imagedream_sdxl.evaluate --model imagedream
```

The evaluation downloads two [published SDXL examples](https://huggingface.co/datasets/Peng-Wang/ImageDream) and scores four views per example against the image after compositing. The archived CLIP ViT-L/14 cosine was **0.8551467061042786** on the two selected examples.
