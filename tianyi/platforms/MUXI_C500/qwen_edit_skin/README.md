# Qwen Edit Skin on MetaX C500

The [Skin LoRA](https://huggingface.co/tlennon-ie/qwen-edit-skin) enhances skin detail in portraits. It adds the author’s skin-detail trigger before the instruction and uses adapter weight 0.8 on [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509).

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500), set
`MUXI_RENDER_DEVICE` to the allocated render node and place a photo in
`outputs/person.jpg`. The first run downloads the base weights and adapter.

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_skin/run.sh \
  --image /outputs/person.jpg --prompt 'Keep the lighting soft.' \
  --seed 42 --output /outputs/result.png
```

The [A100 settings](../../../models/qwen_edit_skin/config.json) resize the RGB input to 512 × 512. Both platforms use BF16, sequential CPU offload, 12 steps, true CFG 4 and a single space as the negative prompt.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 single-turn edits
with CPU seeds 42–91. The Judge receives the original instruction,
source image and generated result. C500 scored 3.48/5 and A100 scored 3.46/5.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_skin
```
