# MagicQuill

MagicQuill combines an SD 1.5 checkpoint with BrushNet and ControlNet for
local image edits. This recipe runs the author's editing class on one A100
using the shared `a100-cu124` image.

Example inputs · [castle-mask.png](castle-mask.png) · [castle.jpg](castle.jpg)

```bash
bash tianyi/models/magicquill/run.sh \
    --image /workspace/tianyi/models/magicquill/castle.jpg --mask /workspace/tianyi/models/magicquill/castle-mask.png \
    --prompt "Add a red umbrella" --seed 42 --output outputs/edited.png
python3 -m evaluation.imgedit.evaluate --model magicquill
```

The archived `M001162-edit-08` run used 512 × 512 inputs, a fixed elliptical
mask, and 20 Euler ancestral steps with the Karras schedule. Its
[ImgEdit50](../../../evaluation/imgedit/README.md) score was **2.37 / 5 = 0.474**.

[MagicQuill authors and license](https://github.com/magic-quill/MagicQuill/tree/8958300027238b259cfcabbc8aa38793d7c4ac47) · [Checkpoints](https://huggingface.co/LiuZichen/MagicQuill-models/tree/2d6d8782f1277902ce910c0189d82baee40cab6c)
