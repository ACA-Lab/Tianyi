# Stable Diffusion 1.5 image editing on MetaX C500

[Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) edits an input image from a text prompt. The Diffusers pipeline uses the original PNDM scheduler, image processor and CLIP safety checker.

## Inference

Build the shared image from the repository root. Set `MUXI_RENDER_DEVICE` to your assigned card and point `TIANYI_ASSET_DIR` at the directory containing the input image. The first run downloads the weights from Hugging Face.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/sd15_diffusers_img2img/run.sh \
  --image /assets/landscape.jpg --prompt 'A watercolor painting of the landscape' \
  --seed 42 --output /outputs/watercolor.png
```

The [A100 configuration](../../../models/sd15_diffusers_img2img/config.json) resizes the source to 768 × 512 and uses FP16, 50 requested steps, strength 0.75 and guidance 7.5. The launcher enables A100-compatible random sampling for the VAE and diffusion noise.

## Evaluation

Follow the [ImgEdit setup](../../../../evaluation/imgedit/README.md) to prepare the 50 single-turn requests and Judge weights. Each request uses its original instruction and a seed from 42 to 91.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model sd15_diffusers_img2img
```
