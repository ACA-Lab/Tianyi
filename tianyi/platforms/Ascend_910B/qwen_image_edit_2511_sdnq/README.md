# Qwen-Image-Edit-2511 SDNQ on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads the [weights](https://huggingface.co/kanttouchthis/Qwen-Image-Edit-2511-ComfyUI-SDNQ) from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/qwen_image_edit_2511_sdnq/run.sh --image /outputs/input.jpg --prompt 'Turn the photo into a watercolor.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_image_edit_2511_sdnq
```
