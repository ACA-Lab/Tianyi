# Stable Diffusion Image Variations on MetaX C500

This Lambda model generates an image variation from a CLIP image embedding. Both launchers use the FP16 checkpoint, 50 PNDM steps, guidance 3 and CPU-seeded noise. The input is resized to 224 × 224 with bicubic interpolation and antialiasing disabled. [Hugging Face checkpoint](https://huggingface.co/lambda/sd-image-variations-diffusers/tree/42bc0ee1726b141d49f519a6ea02ccfbf073db2e)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

Example input · [castle.jpg](../../../models/sd_image_variations/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/sd_image_variations/run.sh \
  --image /workspace/tianyi/models/sd_image_variations/castle.jpg --seed 42 \
  --output /outputs/variation.png
```

The benchmark uses 100 ImageNetV2 photos and the checkpoint's own CLIP image encoder. Mean paired cosine was 0.734561 on C500 and 0.734059 on A100. [Dataset and evaluation](../../../../evaluation/imagenetv2_image_variations/README.md)

```sh
python3 -m evaluation.imagenetv2_image_variations.evaluate_MUXIC500
```
