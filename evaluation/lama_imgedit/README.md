# LaMa ONNX on ImgEdit

The evaluator downloads the public ImgEdit archive and reproduces the same 50 RGB crops and binary masks on A100 and C500. LaMa takes a 512 × 512 crop and its mask. The Judge reads the original source and instruction with the repaired image, using the shared ImgEdit scoring protocol. [Crop and mask fixtures](fixtures.jsonl) · [ImgEdit download and Judge](../imgedit/README.md)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 setup](../../tianyi/platforms/MUXI_C500/whitebox_cartoonizer/README.md)

```sh
python3 -m evaluation.lama_imgedit.evaluate_MUXIC500 --model lama_onnx
```
