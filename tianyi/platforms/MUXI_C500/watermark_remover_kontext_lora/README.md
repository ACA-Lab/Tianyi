# Watermark Remover with FLUX.1 Kontext on MetaX C500

This LoRA removes overlaid marks from an image while preserving the surrounding
texture. The runner passes the original width and height to Kontext with
automatic resizing and a maximum area of 1,048,576 pixels. It shares the
[A100 settings](../../../models/watermark_remover_kontext_lora/config.json)
for BF16 inference, adapter scale 1, 28 steps and guidance 2.5.

## Inference

Set `MUXI_RENDER_DEVICE` for the [shared C500 image](../whitebox_cartoonizer/README.md).
The runner loads the [Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)
from ModelScope and the [adapter](https://huggingface.co/prithivMLmods/Kontext-Watermark-Remover/tree/551779e04e9f40720824b99e70fee253682dc91d)
from Hugging Face. It prepends the removal instruction to your prompt.

Example input · [castle.jpg](../../../models/watermark_remover_kontext_lora/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/watermark_remover_kontext_lora/run.sh \
  --image /workspace/tianyi/models/watermark_remover_kontext_lora/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/watermark_remover_kontext_lora/edited.png
```

## Evaluation

The [ImgEdit evaluator](../../../../evaluation/imgedit/README.md) downloads
the [benchmark and Judge](https://huggingface.co/datasets/sysuyy/ImgEdit).
It generates 50 edits with CPU seeds 42–91 and scores them against the original
images and instructions.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model watermark_remover_kontext_lora
```
