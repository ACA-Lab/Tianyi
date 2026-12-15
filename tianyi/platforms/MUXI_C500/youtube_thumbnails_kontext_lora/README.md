# YouTube Thumbnails Kontext LoRA on MetaX C500

This adapter turns a photo and a short instruction into a YouTube thumbnail.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
Place a source photo in `outputs/input.jpg`. The first run downloads [FLUX.1 Kontext](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev)
from ModelScope and the [adapter](https://huggingface.co/fal/Youtube-Thumbnails-Kontext-Dev-LoRA) from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/youtube_thumbnails_kontext_lora/run.sh \
  --image /outputs/input.jpg --prompt 'Give the sky a bright sunset and make the foreground stand out.' \
  --seed 42 --output /outputs/result.png
```

The [adapter author](https://huggingface.co/fal/Youtube-Thumbnails-Kontext-Dev-LoRA)
recommends a 1536×1024 input. The pipeline crops to that size with Lanczos
and generates a 768×512 thumbnail in BF16 with 20 steps, guidance 3.5 and LoRA weight 0.45.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) compares 50 outputs with the original photos and their editing instructions.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model youtube_thumbnails_kontext_lora
```
