# YouTube Thumbnails Kontext LoRA on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads [Kontext](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev) from ModelScope and the [LoRA](https://huggingface.co/fal/Youtube-Thumbnails-Kontext-Dev-LoRA) from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/youtube_thumbnails_kontext_lora/run.sh --image /outputs/input.jpg --prompt 'Use bold colors and a dramatic background.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model youtube_thumbnails_kontext_lora
```
