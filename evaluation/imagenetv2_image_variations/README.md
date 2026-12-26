# ImageNetV2 Diffusers image variations

The benchmark uses 100 images from the ImageNetV2 Matched Frequency validation split. The sample is drawn with seed 1058 and ordered by original file path. Each generation uses seed 42 plus its position. [ImageNetV2 archive](https://huggingface.co/datasets/vaishaal/ImageNetV2/tree/d626240be2538720e83103a0e1178d24aca8b12c)

Both launchers generate one variation per input in FP16 with 50 PNDM steps and guidance 3. The checkpoint's CLIP image encoder measures similarity between each input and its variation. The evaluator reports mean paired cosine and CLIP feature distances.

```sh
python3 -m evaluation.imagenetv2_image_variations.evaluate
```

On C500, build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 image](../../dockerfiles/Dockerfile_MUXIC500)

```sh
python3 -m evaluation.imagenetv2_image_variations.evaluate_MUXIC500
```
