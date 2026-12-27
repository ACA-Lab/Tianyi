# QuantStack Qwen-Image-Edit-2509 Q6_K on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads the [Q6_K checkpoint](https://huggingface.co/QuantStack/Qwen-Image-Edit-2509-GGUF), [text encoder](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI) and [VAE](https://huggingface.co/circlestone-labs/Anima).

```bash
bash tianyi/platforms/Ascend_910B/quantstack_qwen_image_edit_2509_gguf/run.sh \
  --image /outputs/input.jpg --prompt 'Turn the photo into a watercolor.' \
  --seed 42 --output /outputs/edit.png
```

Score 50 edits with [ImgEdit Judge](https://huggingface.co/datasets/sysuyy/ImgEdit).

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model quantstack_qwen_image_edit_2509_gguf
```
