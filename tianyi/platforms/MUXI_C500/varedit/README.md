# VAREdit 2B on MetaX C500

[VAREdit](https://github.com/HiDream-ai/VAREdit/tree/31c9868853577c8640a8a348ae3f9d5e1b27d9b7)
edits a photograph from a text instruction. The 2B model works on a padded
512-pixel square and restores the original dimensions. This runner uses
the [A100 sampler settings](../../../models/varedit/config.json) with CFG 3
and temperature 0.1. It applies rotary embeddings on CPU and computes
attention in blocks on C500.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the [2B checkpoint and T5 encoder](https://huggingface.co/HiDream-ai/VAREdit/tree/290181d9b28d6f98ea47afa9cde6b78c48f8145a)
and the [Infinity VAE](https://huggingface.co/FoundationVision/Infinity/tree/e7108923249fb3c836ebfbc3f4b4d318d6131293)
from Hugging Face.

Example input · [input.jpg](../../../models/varedit/input.jpg)

```sh
bash tianyi/platforms/MUXI_C500/varedit/run.sh \
  --image /workspace/tianyi/models/varedit/input.jpg \
  --prompt 'Add a red scarf' \
  --seed 42 --output /outputs/varedit.png
```

## Evaluation

[ImgEdit50](../../../../evaluation/imgedit/MUXI_C500.md#varedit-2b-on-metax-c500)
compares each edit to the source image and the instruction using the
ImgEdit Judge.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model varedit
```
