# Kontext JPEG Compression Fix on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads [Kontext](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev) from ModelScope and the [LoRA](https://huggingface.co/fofr/flux-kontext-dev-jpeg-compression-fix-lora) from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/kontext_jpeg_compression_fix/run.sh --image /outputs/input.jpg --prompt 'Remove compression artifacts.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model kontext_jpeg_compression_fix
```
