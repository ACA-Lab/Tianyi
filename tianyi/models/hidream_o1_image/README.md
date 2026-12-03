# HiDream O1 Image

```sh
python3 -m evaluation.imgedit.evaluate --model hidream_o1_image
```

The full BF16 model receives one original source image and the editing instruction. It uses the native HiDream O1 sampler on a 512 × 512 canvas, with 50 inference steps, guidance 5.0 and scheduler shift 3.0. The sampler derives its CPU noise seed from the supplied fixture seed. The eight BF16 checkpoint shards and their processor and tokenizer files are downloaded from the scored ModelScope revision. [Checkpoint](https://modelscope.cn/models/HiDream-ai/HiDream-O1-Image/files?Revision=ca7a30dd50e6bfd572da403a93b69d56033f7334) · [Native sampler](https://github.com/HiDream-ai/HiDream-O1-Image/blob/3237a638a5c2c7be106b0175958f4c0db8c2dfbf/models/pipeline.py)

Run `M000816-edit-03` scored 50 original ImgEdit single-turn examples on one A100-SXM4-40GB. All 50 outputs were 512 × 512. The mean was **3.89/5 (0.778)**, including 14 replies that violated the Judge’s dimension-order instruction. [ImgEdit subset and scoring](../../../evaluation/imgedit/README.md)
