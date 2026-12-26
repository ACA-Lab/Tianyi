# YouTube Thumbnails Kontext LoRA on MLU590

This FLUX.1 Kontext [dev] LoRA edits an image into a YouTube-style thumbnail.
The runner uses the archived LoRA strength of 0.45 and crops RGB inputs to
768 × 512. Generation uses 20 FlowMatch Euler steps and guidance 3.5.
[Model card](https://huggingface.co/fal/Youtube-Thumbnails-Kontext-Dev-LoRA)

Example input · [castle.jpg](../../../models/youtube_thumbnails_kontext_lora/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/youtube_thumbnails_kontext_lora/run.sh \
  --image /workspace/tianyi/models/youtube_thumbnails_kontext_lora/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/thumbnail.png
```

ImgEdit uses the same 50 fixtures and instructions as the A100 benchmark.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model youtube_thumbnails_kontext_lora
```
