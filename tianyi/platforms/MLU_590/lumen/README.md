# Lumen on MLU590

Lumen relights a video from a text prompt and a time-aligned foreground mask.
The shared MLU590 image includes the author's DiffSynth pipeline. The inference
script downloads the Lumen transformer and Wan VAE, text encoder and image encoder
from Hugging Face.
[Author code](https://github.com/Kunbyte-AI/Lumen/tree/e0334509001d99f8e1ebdf7743640c1627e45c7e)
· [Lumen weights](https://huggingface.co/Kunbyte/Lumen/tree/988e9dd6b7d0d4ccad2caf71aabe85659b227cab)
· [Wan components](https://huggingface.co/alibaba-pai/Wan2.1-Fun-1.3B-Control/tree/ce96ebd52b1134d2c8a903ceb491ab27aa1e5b7c)

Put the source and mask videos under `outputs/` at the repository root.
The output MP4 places the 49 sampled source frames on the left and the
relit frames on the right.

```bash
MLU_CARD=0 tianyi/platforms/MLU_590/lumen/run.sh \
  --video /outputs/source.mp4 --mask /outputs/mask.mp4 \
  --prompt '一个人, 在室内, 卧室, 白天, 阳光从窗户照射进来, 洒在屋子里的床上' \
  --output /outputs/relit.mp4
```

```bash
MLU_CARD=0 python3 evaluation/lumen_relighting/evaluate_MLU590.py --model lumen
```

Evaluation downloads the author's clip and mask and runs 50 steps at seed 42.
It writes the video and foreground SSIM to `outputs/lumen-mlu590/`.
The SSIM compares the relit foreground with the source foreground.
