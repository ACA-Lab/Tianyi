# VoxTell v1.1 on MetaX C500

VoxTell segments anatomical structures in a NIfTI volume from a list of
labels. Both platforms load the same v1.1 checkpoint and its published label
embedding bank. Each label produces a separate NIfTI mask.
[Published weights](https://huggingface.co/mrokuss/VoxTell/tree/0809ac94c5ed594198bf4e85d63245cf222464d7)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the allocated card's render node.

```bash
tianyi/platforms/MUXI_C500/voxtell/run.sh --input /outputs/ct.nii.gz \
  --output-dir /outputs/masks --labels liver "right kidney" --seed 42
```

The [Pediatric-CT-SEG evaluation](../../../../evaluation/voxtell_pediatric_ct/README.md)
uses the public CT and expert masks for case 355.

```bash
python3 -m evaluation.voxtell_pediatric_ct.evaluate_MUXIC500
```
