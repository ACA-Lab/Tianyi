# Qwen Edit 2509 Texture Application

Example input · [castle.jpg](castle.jpg)

```sh
tianyi/models/qwen_edit_apply_texture/run.sh --image /workspace/tianyi/models/qwen_edit_apply_texture/castle.jpg \
  --prompt "Apply crochet texture to the castle tower" --output /outputs/crochet.png
```

The BF16 adapter uses sequential CPU offload on one A100. [Adapter](https://huggingface.co/tarn59/apply_texture_qwen_image_edit_2509) · [Base](https://huggingface.co/Qwen/Qwen-Image-Edit-2509)

```sh
python3 -m evaluation.imgedit.evaluate --model qwen_edit_apply_texture
```

The 50-image evaluation uses the original ImgEdit50 images and the recorded author-template crochet prompts. Archived run M002004-edit-11 averaged **3.06/5 (0.612)**. [ImgEdit Judge](../../../evaluation/imgedit/)
