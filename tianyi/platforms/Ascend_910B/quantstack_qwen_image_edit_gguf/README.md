# QuantStack Qwen-Image-Edit Q6_K on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads the [Q6_K weights and VAE](https://huggingface.co/QuantStack/Qwen-Image-Edit-GGUF) and [text encoder](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI) from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/quantstack_qwen_image_edit_gguf/run.sh \
  --image /outputs/input.jpg --prompt 'Turn the photo into a watercolor.' \
  --seed 42 --output /outputs/edit.png
```

Score 50 edits with [ImgEdit Judge](https://huggingface.co/datasets/sysuyy/ImgEdit).

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model quantstack_qwen_image_edit_gguf
```
