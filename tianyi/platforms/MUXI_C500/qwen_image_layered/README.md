# Qwen-Image-Layered BF16 on MetaX C500

[Qwen-Image-Layered](https://huggingface.co/Qwen/Qwen-Image-Layered)
separates a picture into four transparent layers. The model captions
the image in English and uses that description to guide decomposition.

## Inference

Follow the [C500 setup](../README.md#setup) for one card and place a photo
in `outputs/photo.jpg`. The first run downloads the BF16 weights.
The text encoder stays on the card while sequential CPU offload handles
the remaining components.

```sh
bash tianyi/platforms/MUXI_C500/qwen_image_layered/run.sh \
  --image /outputs/photo.jpg --seed 42 --output /outputs/layers
```

The runner uses 50 steps, true CFG 4 and the 640-pixel resolution bucket.
It writes `layer_00.png` through `layer_03.png` in composition order.

## Evaluation

[PIE-Bench reconstruction](../../../../evaluation/pie_layer_reconstruction/README.md)
measures how closely the composite reproduces each of 100 source photos.

```sh
python3 -m evaluation.pie_layer_reconstruction.evaluate_MUXIC500 --model qwen_image_layered
```
