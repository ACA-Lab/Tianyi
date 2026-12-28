# Qwen Image Edit 2509 Apply Texture on Ascend 910B

The runner downloads [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) and the [Apply Texture LoRA](https://huggingface.co/tarn59/apply_texture_qwen_image_edit_2509).

```bash
bash tianyi/platforms/Ascend_910B/qwen_edit_apply_texture/run.sh \
    --image /workspace/tianyi/models/qwen_edit_apply_texture/castle.jpg \
    --prompt "Apply crochet texture to the castle tower" --output /outputs/crochet.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) images with the [crochet prompts](../../../models/qwen_edit_apply_texture/imgedit_instructions.json).

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_edit_apply_texture
```
