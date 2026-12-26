# MagicQuill on MetaX C500

[MagicQuill](https://github.com/magic-quill/MagicQuill/tree/8958300027238b259cfcabbc8aa38793d7c4ac47) combines BrushNet and ControlNet with Stable Diffusion 1.5 to edit a masked region. White pixels in the mask mark the area to change.

## Inference

[Build the shared image](../README.md#setup) from the repository root and set `MUXI_RENDER_DEVICE` to the assigned card's render node. The launcher downloads the [five model files](https://huggingface.co/LiuZichen/MagicQuill-models/tree/2d6d8782f1277902ce910c0189d82baee40cab6c) and uses the [A100 settings](../../../models/magicquill/config.json). The sampler runs 20 Euler ancestral steps at 512 × 512 with the Karras schedule and CFG 5.

Example inputs · [castle-mask.png](../../../models/magicquill/castle-mask.png) · [castle.jpg](../../../models/magicquill/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/magicquill/run.sh \
  --image /workspace/tianyi/models/magicquill/castle.jpg \
  --mask /workspace/tianyi/models/magicquill/castle-mask.png \
  --prompt 'Add a red umbrella' \
  --seed 42 --output /outputs/magicquill/edited.png
```

## Evaluation

Without a supplied mask, the pipeline uses the fixed ellipse from the A100 benchmark. [ImgEdit](../../../../evaluation/imgedit/README.md) applies it to 50 images and scores each edit against the original image and instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model magicquill
```
