# Watermark Anything on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads [Meta’s checkpoint](https://huggingface.co/facebook/watermark-anything) and embeds a 32-bit message.

```bash
bash tianyi/platforms/Ascend_910B/watermark_anything/run.sh --image /outputs/input.jpg --message 10110010100011110010101001001101 --output /outputs/marked.png
python3 -m evaluation.imagenetv2_watermark.evaluate_ascend910b --model watermark_anything
```

One NPU processes the same 100 [ImageNetV2](https://huggingface.co/datasets/vaishaal/ImageNetV2) images as the four A100 shards. Evaluation checks recovery before and after JPEG compression or resizing.
