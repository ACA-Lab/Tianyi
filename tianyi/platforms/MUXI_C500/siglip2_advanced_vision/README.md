# Advanced Vision SigLIP2 SO400M/16 on MetaX C500

This image-text retrieval model pairs the 512-pixel [Advanced Vision SigLIP2 tower](https://huggingface.co/ostris/ComfyUI-Advanced-Vision/tree/667d6988e049e2c5697ed694d8601ea810c33f28) with Google's [matching text encoder](https://huggingface.co/google/siglip2-so400m-patch16-512/tree/ceea1cba8130d8271436da4828633198c176a775). It encodes images and captions in BF16 and computes cosine similarities from normalized FP32 features.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The example prints one similarity per caption.

```sh
bash tianyi/platforms/MUXI_C500/siglip2_advanced_vision/run.sh \
  --image /outputs/skier.jpg --text 'a skier' 'a cyclist'
```

The [COCO retrieval evaluation](../../../../evaluation/coco2017_retrieval/README.md) uses the same 100 validation photographs and 500 captions on both platforms.

```sh
python3 -m evaluation.coco2017_retrieval.evaluate_MUXIC500 --model siglip2_advanced_vision
```
