# Nunchaku Qwen-Image-Edit on MetaX C500

Qwen-Image-Edit changes a source image according to a text instruction. This version pairs the [Nunchaku INT4 rank-32 transformer](https://huggingface.co/nunchaku-ai/nunchaku-qwen-image-edit) with [Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) in BF16. The C500 adapter unpacks the checkpoint and runs the group-wise INT4 projections with Triton.

Mount the directory containing `source.jpg` through `TIANYI_ASSET_DIR`. The launcher downloads both checkpoints from Hugging Face.

```sh
TIANYI_ASSET_DIR=/path/to/images bash tianyi/platforms/MUXI_C500/nunchaku_qwen_image_edit/run.sh \
  --image /assets/source.jpg --prompt 'Turn the scene into a watercolor painting.' \
  --seed 42 --output /outputs/nunchaku_qwen_image_edit/watercolor.png
```

The [shared settings](../../../models/nunchaku_qwen_image_edit/config.json) use 50 steps, true CFG 4 and a single space as the negative prompt. On the 50 [ImgEdit-Bench examples](../../../../evaluation/imgedit/README.md), the normalized Judge scores were **0.770** on C500 and **0.786** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model nunchaku_qwen_image_edit
```
