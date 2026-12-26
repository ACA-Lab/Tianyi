# Nunchaku Qwen-Image-Edit-2509 on MetaX C500

This model edits an image from a text instruction. It pairs the
[rank-32 INT4 transformer](https://huggingface.co/nunchaku-ai/nunchaku-qwen-image-edit-2509/tree/e93a5fb77403d02a5a73c7cc8707b292c6ebc659)
with [Qwen-Image-Edit-2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e)
in BF16. C500 uses Triton to compute the INT4 projections in groups of 64.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to one assigned render node. The first run downloads both checkpoints and uses the
[A100 settings](../../../models/nunchaku_qwen_image_edit_2509/config.json)
of 40 steps, true CFG 4 and a single space as the negative prompt.

Example input · [castle.jpg](../../../models/nunchaku_qwen_image_edit_2509/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/nunchaku_qwen_image_edit_2509/run.sh \
  --image /workspace/tianyi/models/nunchaku_qwen_image_edit_2509/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/clay.png
```

## Evaluation

[ImgEdit-Bench](../../../../evaluation/imgedit/README.md) uses 50 source
images and instructions with CPU seeds 42–91. ImgEdit Judge rates each
edit on three dimensions.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model nunchaku_qwen_image_edit_2509
```
