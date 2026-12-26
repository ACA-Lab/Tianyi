# Stable Diffusion XL Base 1.0 image editing on MLU590

SDXL Base edits a source image from a text prompt using the
[Diffusers image-to-image pipeline](https://huggingface.co/docs/diffusers/en/api/pipelines/stable_diffusion/stable_diffusion_xl#image-to-image).
It loads the [pinned ModelScope checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0/files?Revision=3bc892782d6062ef9e880390ee8b2d5d69273f38)
in FP16 and resizes the source to 1024 × 1024. The Euler scheduler runs
40 denoising steps with 50 requested steps, strength 0.8 and guidance 10.5.

Example input · [castle.jpg](../../../models/sdxl_base_1_img2img/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/sdxl_base_1_img2img/run.sh \
  --image /workspace/tianyi/models/sdxl_base_1_img2img/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

ImgEdit downloads the 50 source images and instructions, generates one edit
for each and scores the results with ImgEdit Judge.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model sdxl_base_1_img2img
```
