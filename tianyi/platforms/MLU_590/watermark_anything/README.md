# Watermark Anything on MLU590

Watermark Anything embeds a 32-bit message in an RGB image at its original dimensions. The MLU runner loads Meta's checkpoint and uses the same image normalization and message format as A100. [Checkpoint](https://huggingface.co/facebook/watermark-anything/tree/88ffb2cd1079a76b01d6beda8bf2a433c25fa881)

Example input · [castle.jpg](../../../models/watermark_anything/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/watermark_anything/run.sh \
  --image /workspace/tianyi/models/watermark_anything/castle.jpg \
  --message 01010101010101010101010101010101 --output /outputs/marked.png
```

The evaluation uses 100 ImageNetV2 images and measures bit recovery on clean, JPEG-compressed and resized outputs. [Evaluation protocol](../../../../evaluation/imagenetv2_watermark/README.md)

```sh
python3 evaluation/imagenetv2_watermark/evaluate_MLU590.py --model watermark_anything
```
