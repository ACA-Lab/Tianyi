# Stable Diffusion Image Variations on MLU590

Generate an image variation from the input’s CLIP embedding. The runner uses the original FP16 checkpoint, 50 PNDM steps, guidance 3 and CPU-seeded noise. [Checkpoint](https://huggingface.co/lambda/sd-image-variations-diffusers/tree/42bc0ee1726b141d49f519a6ea02ccfbf073db2e)

Example input · [castle.jpg](../../../models/sd_image_variations/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/sd_image_variations/run.sh \
  --image /workspace/tianyi/models/sd_image_variations/castle.jpg --seed 42 \
  --output /outputs/variation.png
```

The evaluator generates a variation for each of 100 ImageNetV2 references and reports paired CLIP cosine similarity, CLIP FID and CLIP KID. [ImageNetV2](https://huggingface.co/datasets/vaishaal/ImageNetV2)

```sh
python3 evaluation/imagenetv2_image_variations/evaluate_MLU590.py --model sd_image_variations
```
