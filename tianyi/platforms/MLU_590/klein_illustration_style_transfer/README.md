# FLUX.2 Klein Illustration Style Transfer on MLU590

The `cifk4002` LoRA transfers the style of a second image to the content
of the first. The runner downloads the pinned BF16 Klein 4B base and LoRA
from Hugging Face. It uses 16 steps and guidance 4.0. Both images are
resized to the content aspect ratio on a 64-pixel grid with a long side
of 768 pixels.

Put the content and style images in the directory mounted as `/outputs`.

```sh
bash tianyi/platforms/MLU_590/klein_illustration_style_transfer/run.sh \
  --image /outputs/content.png /outputs/style.png \
  --prompt "Transfer the style of image2 to image1." --seed 42 \
  --output /outputs/stylized.png
```

OmniConsistency evaluates 100 transfers from the Oil Painting and Van Gogh
sets. DINOv2 compares each result with its paired target and original content.

```sh
python3 evaluation/omni_consistency/evaluate_MLU590.py --model klein_illustration_style_transfer
```
