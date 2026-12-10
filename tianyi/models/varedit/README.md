# VAREdit 2B

VAREdit edits a source image using a text instruction. This entry runs the 512-pixel checkpoint with the author's padding and cropping, restoring the source dimensions.

Example input · [input.jpg](input.jpg)

```bash
bash tianyi/models/varedit/run.sh --image /workspace/tianyi/models/varedit/input.jpg \
  --prompt "Add a red scarf" --output /outputs/varedit.png
python3 -m evaluation.imgedit.evaluate --model varedit
```

The archived one-A100 run used CFG 3 and temperature 0.1. ImgEdit50 scored **0.678** (3.39/5). [Author code](https://github.com/HiDream-ai/VAREdit/tree/31c9868853577c8640a8a348ae3f9d5e1b27d9b7) · [Checkpoint](https://huggingface.co/HiDream-ai/VAREdit/tree/290181d9b28d6f98ea47afa9cde6b78c48f8145a) · [Infinity VAE](https://huggingface.co/FoundationVision/Infinity/tree/e7108923249fb3c836ebfbc3f4b4d318d6131293)
