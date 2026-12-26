# Calcuis Qwen-Image-Edit GGUF on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads the [weights](https://huggingface.co/calcuis/qwen-image-edit-gguf) from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/calcuis_qwen_image_edit_gguf/run.sh --image /outputs/input.jpg --prompt 'Turn the photo into a watercolor.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model calcuis_qwen_image_edit_gguf
```
