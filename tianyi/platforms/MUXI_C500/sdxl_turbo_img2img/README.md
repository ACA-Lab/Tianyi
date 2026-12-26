# SDXL-Turbo image-to-image on MetaX C500

SDXL-Turbo edits an image in a few denoising steps. Both platforms use
Diffusers 0.36, an FP16 U-Net and FP32 VAE decoding. The Euler ancestral
scheduler takes a 512 × 512 input with two requested steps, strength 0.5
and guidance 0.

## Inference

Set `MUXI_RENDER_DEVICE` to the allocated card's render node. The shared
`tianyi:muxic500` image downloads the [weights](https://huggingface.co/stabilityai/sdxl-turbo/tree/71153311d3dbb46851df1931d3ca6e939de83304)
from Hugging Face on the first run. Use the [A100 settings](../../../models/sdxl_turbo_img2img/config.json)
with a source image and an editing prompt.

Example input · [castle.jpg](../../../models/sdxl_turbo_img2img/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/sdxl_turbo_img2img/run.sh \
  --image /workspace/tianyi/models/sdxl_turbo_img2img/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/sdxl_turbo_img2img/edited.png
```

## Evaluation

Run the [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) on
the same 50 images and instructions as A100, with seeds 42–91. ImgEdit
Judge scores each edit on three dimensions and reports the normalized mean.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model sdxl_turbo_img2img
```
