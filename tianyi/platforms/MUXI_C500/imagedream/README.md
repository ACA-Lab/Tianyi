# ImageDream on MetaX C500

[ImageDream](https://github.com/ByteDance/ImageDream) generates four 256 × 256
views of an object from an RGBA image and a short description. The pixel
model uses 20 DDIM steps, guidance 5 and FP16 autocast. The seed controls
both the grey background and the sampler.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads
the [pixel checkpoint](https://huggingface.co/Peng-Wang/ImageDream) and
[OpenCLIP ViT-H/14](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K)
from Hugging Face.

Example input · [object.png](../../../models/imagedream/object.png)

```sh
tianyi/platforms/MUXI_C500/imagedream/run.sh \
  --image /workspace/tianyi/models/imagedream/object.png \
  --prompt 'A ceramic mug' \
  --seed 42
```

The [SDXL example evaluation](../../../../evaluation/imagedream_sdxl/README.md)
downloads two examples from [Hugging Face](https://huggingface.co/datasets/Peng-Wang/ImageDream).
It scores four views per object against the composited input with CLIP ViT-L/14.

```sh
python3 -m evaluation.imagedream_sdxl.evaluate_MUXIC500 --model imagedream \
  --output-dir outputs/imagedream/imagedream_sdxl_muxic500
```
