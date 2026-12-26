# iOS Emoji Kontext LoRA on MLU590

This FLUX.1 Kontext LoRA turns a source image into an emoji-style illustration. The runner uses the full RGB source and produces a 512 × 512 image with BF16, 20 FlowMatch Euler steps, and guidance 3.5. The pinned [LoRA](https://huggingface.co/starsfriday/Kontext-Emoji-LoRA/tree/3ac64e323d86ce5268b87676f5ae7e861e26f12f) and [Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33) download on first use.

## Inference

The runner adds the author's style instruction to the prompt.

Example input · [portrait.jpg](../../../models/ios_emoji_kontext_lora/portrait.jpg)

```bash
tianyi/platforms/MLU_590/ios_emoji_kontext_lora/run.sh \
  --image /workspace/tianyi/models/ios_emoji_kontext_lora/portrait.jpg \
  --prompt 'Keep the expression and the pose.' \
  --seed 42 --output /outputs/emoji.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model ios_emoji_kontext_lora
```

The 50 ImgEdit cases scored 0.440 with this MLU590 runner and 0.458 in the A100 archive.
