# Watermark Anything

Embed a 32-bit message in an RGB image with Meta's Watermark Anything checkpoint. The encoder preserves the input dimensions. [Model weights](https://huggingface.co/facebook/watermark-anything) · [Author implementation](https://github.com/facebookresearch/watermark-anything)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/watermark_anything/run.sh --image /workspace/tianyi/models/watermark_anything/castle.jpg --message 01010101010101010101010101010101 --output /outputs/marked.png
python3 evaluation/imagenetv2_watermark/evaluate.py --model watermark_anything
```

On 100 ImageNetV2 images the model recovered 3,185 of 3,200 embedded bits in the clean condition, for a bit accuracy of **0.9953125**. [Full evaluation](../../../evaluation/imagenetv2_watermark/README.md)
