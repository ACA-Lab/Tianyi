# Qwen Edit 2509 Texture Application on MetaX C500

This [LoRA](https://huggingface.co/tarn59/apply_texture_qwen_image_edit_2509) applies a crochet texture to a named part of an image while retaining the shape of the object.
It runs on [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509)
with adapter weight 1, BF16 inference and sequential CPU offload.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads the base model and adapter.

Example input · [castle.jpg](../../../models/qwen_edit_apply_texture/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_apply_texture/run.sh \
  --image /workspace/tianyi/models/qwen_edit_apply_texture/castle.jpg \
  --prompt 'Apply crochet texture to the castle tower' \
  --seed 42 --output /outputs/texture.png
```

The [A100 settings](../../../models/qwen_edit_apply_texture/config.json) use 40 steps,
true CFG 4, guidance 1 and a single space as the negative prompt.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses the same 50 source
images, [task instructions](../../../models/qwen_edit_apply_texture/imgedit_instructions.json)
and CPU seeds 42–91 as A100. C500 scored 3.21/5 and A100 scored 3.06/5.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_apply_texture
```
