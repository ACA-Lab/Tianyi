# Stable Diffusion Image Variations

Generate a variation from an input image. The archived A100 run used FP16, 50 PNDM steps, guidance 3 and CPU-seeded noise. The CLIP input uses a 224 × 224 bicubic resize with antialiasing disabled. [Checkpoint](https://huggingface.co/lambda/sd-image-variations-diffusers/tree/42bc0ee1726b141d49f519a6ea02ccfbf073db2e)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/sd_image_variations/run.sh --image /workspace/tianyi/models/sd_image_variations/castle.jpg --seed 42 \
    --output /outputs/variation.png
```

```sh
python3 evaluation/imagenetv2_image_variations/evaluate.py
```

The evaluation compares the 100 generated images with their ImageNetV2 references using the pipeline's CLIP image encoder. Archived mean paired cosine was **0.73405860**, with CLIP FID **0.42230752** and CLIP KID **0.0000696215**. The original run distributed the independent samples across eight A100s. The reproduction processes the same requests on one GPU. [ImageNetV2](https://huggingface.co/datasets/vaishaal/ImageNetV2)
