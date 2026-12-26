# Stable Diffusion XL Base 1.0 image-to-image on MetaX C500

SDXL Base edits a source image using a text prompt. The FP16 pipeline resizes the input to 1024 × 1024 and uses the Euler scheduler with 50 requested steps, strength 0.8 and guidance 10.5 on both platforms. The first run downloads the pinned [SDXL components from ModelScope](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0/files?Revision=3bc892782d6062ef9e880390ee8b2d5d69273f38).

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/sdxl_base_1_img2img/run.sh \
  --image /assets/input.jpg --prompt "Turn the scene into a watercolor illustration" \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model sdxl_base_1_img2img
```

The accepted C500 run scored **0.490** on the same 50 samples as A100, which scored **0.512**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
