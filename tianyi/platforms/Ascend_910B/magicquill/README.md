# MagicQuill on Ascend 910B

Edit the castle photo with its mask. The first run downloads the
[MagicQuill weights](https://huggingface.co/LiuZichen/MagicQuill-models).

```bash
bash tianyi/platforms/Ascend_910B/magicquill/run.sh \
    --image /workspace/tianyi/models/magicquill/castle.jpg \
    --mask /workspace/tianyi/models/magicquill/castle-mask.png \
    --prompt "Add a red umbrella" --output /outputs/edited.png
```

[ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) uses the default elliptical mask
for all 50 edits at 512 × 512.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model magicquill
```
