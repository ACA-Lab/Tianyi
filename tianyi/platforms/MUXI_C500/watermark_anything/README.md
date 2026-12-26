# Watermark Anything on MetaX C500

Watermark Anything embeds a 32-bit message in an image. C500 uses the same FP32 checkpoint, embedder and detector as A100. [Model weights](https://huggingface.co/facebook/watermark-anything/tree/88ffb2cd1079a76b01d6beda8bf2a433c25fa881)

## Inference

Build the shared C500 image, select a render node. The inference entry point downloads the checkpoint from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [castle.jpg](../../../models/watermark_anything/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/watermark_anything/run.sh \
  --image /workspace/tianyi/models/watermark_anything/castle.jpg \
  --message 01010101010101010101010101010101 --output /outputs/marked.png
```

## Evaluation

Both platforms recovered **3,185 of 3,200 bits** in the clean condition on the same 100 ImageNetV2 images. At JPEG quality 75, C500 recovered 3,028 bits and A100 recovered 3,034. After bicubic resizing, both recovered 3,182 bits. [ImageNetV2 evaluation](../../../../evaluation/imagenetv2_watermark/README.md)

```sh
python3 -m evaluation.imagenetv2_watermark.evaluate_MUXIC500 --model watermark_anything
```
