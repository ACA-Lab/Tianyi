# Qwen Image Edit InStyle on MetaX C500

InStyle uses a reference image to guide the style of a new image. The runner
crops the source at (875, 400, 2015, 1570) and resizes the crop to 512 × 512
with Lanczos. Pillow fills any area outside the source with black. The
[A100 configuration](../../../models/qwen_edit_instyle/config.json) uses
BF16, 50 steps, true CFG 4 and a single space as the negative prompt.

## Inference

Use the [shared C500 image](../whitebox_cartoonizer/README.md) and set
`MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads
[Qwen Image Edit](https://huggingface.co/Qwen/Qwen-Image-Edit/tree/ac7f9318f633fc4b5778c59367c8128225f1e3de)
and the [InStyle adapter](https://huggingface.co/peteromallet/Qwen-Image-Edit-InStyle/tree/af620a5760ce25a92d0655ef071e11b200f31186).
Choose a source at least 2015 pixels wide and 1570 pixels tall to fill the crop.
The runner adds the style instruction to your prompt.

Example input · [flux-clay.jpg](../../../models/qwen_edit_instyle/flux-clay.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_instyle/run.sh \
  --image /workspace/tianyi/models/qwen_edit_instyle/flux-clay.jpg \
  --prompt 'A small fishing boat at sunrise.' \
  --seed 42 --output /outputs/qwen_edit_instyle/lake.png
```

## Evaluation

The [ImgEdit evaluator](../../../../evaluation/imgedit/README.md) downloads
the [benchmark and Judge](https://huggingface.co/datasets/sysuyy/ImgEdit)
and runs 50 edits with CPU seeds 42–91. The Judge sees each original image
and instruction, including the five examples whose crops contain only padding.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_instyle
```
