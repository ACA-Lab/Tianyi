# Qwen Edit 2509 Texture Extraction

Example input · [castle.jpg](castle.jpg)

```sh
tianyi/models/qwen_edit_extract_texture/run.sh --image /workspace/tianyi/models/qwen_edit_extract_texture/castle.jpg \
  --prompt "Extract rough brown brick texture from the castle tower. Extract into a texture image." \
  --output /outputs/texture.png
```

The BF16 adapter uses sequential CPU offload on one A100. [Adapter](https://huggingface.co/tarn59/extract_texture_qwen_image_edit_2509) · [Base](https://huggingface.co/Qwen/Qwen-Image-Edit-2509)

```sh
python3 -m evaluation.imgedit.evaluate --model qwen_edit_extract_texture
```

The 50-image evaluation uses the original ImgEdit50 images with the recorded texture and object descriptions. Archived run M002006-edit-21 averaged **2.83/5 (0.566)**. [ImgEdit Judge](../../../evaluation/imgedit/)
