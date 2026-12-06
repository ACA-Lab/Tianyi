# Watermark recovery on ImageNetV2

```sh
python3 evaluation/imagenetv2_watermark/evaluate.py --model watermark_anything
```

The evaluator uses 100 images from the ImageNetV2 matched-frequency split, with 25 images per A100. The manifest preserves their hashes and original order. Position `i` generates a 32-bit message with Python's random generator seeded at `42 + i`. [ImageNetV2 archive](https://huggingface.co/datasets/vaishaal/ImageNetV2/tree/d626240be2538720e83103a0e1178d24aca8b12c) · [Selected images](images.jsonl)

The clean decoder reads the embedded tensor before PNG quantization. The other two conditions start from the saved PNG, then apply JPEG quality 75 or bicubic resizing to 192 × 192 and back to 256 × 256. PSNR compares the marked and original RGB tensors in the range [0, 1].

| Condition | Correct bits out of 3,200 | Bit accuracy | Exact 32-bit messages out of 100 |
| --- | ---: | ---: | ---: |
| Clean | 3,185 | 0.9953125 | 96 |
| JPEG 75 | 3,034 | 0.948125 | 68 |
| Bicubic resize | 3,182 | 0.994375 | 96 |

Mean embedding PSNR was 20.4322 dB. The evaluator writes the marked PNGs, expected and recovered bits per image, and aggregate metrics to the output directory.

On C500, use the shared image and select one render node. The evaluator runs the same four groups of 25 images on that card. [C500 setup](../../tianyi/platforms/MUXI_C500/whitebox_cartoonizer/README.md)

```sh
python3 -m evaluation.imagenetv2_watermark.evaluate_MUXIC500 --model watermark_anything
```
