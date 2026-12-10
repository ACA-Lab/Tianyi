# Stable Diffusion Image Conditioned

Generate an image variation with Lambda's original FP32 checkpoint and PLMS sampler. The archived A100 run used 25 steps, guidance 3 and 512 × 512 images. [Model weights](https://huggingface.co/lambda/stable-diffusion-image-conditioned/tree/c24656f0a8ef81625d4fc4ec097dd97971139ad9) · [Original inference](https://github.com/justinpinkney/stable-diffusion/blob/c63ca47a9229ff4e43be391500a0e36c472044bf/scripts/gradio_variations.py)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/sd_image_conditioned/run.sh --image /workspace/tianyi/models/sd_image_conditioned/castle.jpg --seed 42 \
    --output /outputs/variation.png
```

```sh
python3 -m evaluation.imagenetv2_image_conditioned.evaluate
```

The benchmark uses 100 images sampled from the 2019 ImageNetV2 Matched Frequency validation split with seed 1061. The model's own CLIP ViT-L/14 conditioner measures content preservation between each reference and variation. Archived mean paired cosine was **0.70910315**, with CLIP FID **0.46065547** and CLIP KID **0.00009658**. The original run split the independent requests across four A100s. The reproduction runs them on one A100. [ImageNetV2](https://huggingface.co/datasets/vaishaal/ImageNetV2)
