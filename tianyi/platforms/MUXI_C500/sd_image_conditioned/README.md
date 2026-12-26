# Stable Diffusion Image Conditioned on MetaX C500

Lambda's Stable Diffusion checkpoint uses an image embedding as its condition. Both launchers use the FP32 checkpoint and PLMS with 25 steps, guidance 3 and 512 × 512 outputs. [Hugging Face checkpoint](https://huggingface.co/lambda/stable-diffusion-image-conditioned/tree/c24656f0a8ef81625d4fc4ec097dd97971139ad9)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

Example input · [castle.jpg](../../../models/sd_image_conditioned/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/sd_image_conditioned/run.sh \
  --image /workspace/tianyi/models/sd_image_conditioned/castle.jpg --seed 42 \
  --output /outputs/variation.png
```

The benchmark compares 100 generated variations with their ImageNetV2 sources using the model's CLIP image conditioner. Mean paired cosine was 0.698824 on C500 and 0.709103 on A100. [Dataset and evaluation](../../../../evaluation/imagenetv2_image_conditioned/README.md)

```sh
python3 -m evaluation.imagenetv2_image_conditioned.evaluate_MUXIC500
```
