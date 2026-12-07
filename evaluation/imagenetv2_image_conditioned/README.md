# ImageNetV2 image-conditioned variations

The benchmark uses 100 images from the ImageNetV2 Matched Frequency validation split, selected with seed 1061 and ordered by their original paths. Each request uses seed 42 plus its position. [ImageNetV2 archive](https://huggingface.co/datasets/vaishaal/ImageNetV2/tree/d626240be2538720e83103a0e1178d24aca8b12c)

Both launchers generate one image per input with FP32 PLMS, 25 steps, guidance 3 and 512 × 512 outputs. The model's CLIP ViT-L/14 encoder scores each input and generated image. The primary metric averages cosine similarity across all 100 pairs. The evaluator also reports distances between the two sets of CLIP embeddings.

```sh
python3 -m evaluation.imagenetv2_image_conditioned.evaluate
```

On C500, build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 image](../../dockerfiles/Dockerfile_MUXIC500)

```sh
python3 -m evaluation.imagenetv2_image_conditioned.evaluate_MUXIC500
```
