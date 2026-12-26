# Stable Diffusion x4 Upscaler image-to-image

The scored checkpoint supplies the FP16 CLIP text encoder, UNet and VAE, a DDPM low-resolution noise scheduler and a DDIM denoising scheduler. Each RGB fixture is resized to 128 × 128 with Lanczos and upscaled to 512 × 512. Sampling uses 20 steps, guidance 7.5, noise level 20 and the fixture's CUDA seed. [Scored model revision](https://huggingface.co/radames/stable-diffusion-x4-upscaler-img2img/tree/0d7f0c94fc46e6d3a9350a12463194c10381847c)

Example input · [bench-128.png](bench-128.png)

```sh
bash tianyi/models/sd_x4_upscaler_img2img/run.sh \
  --image /workspace/tianyi/models/sd_x4_upscaler_img2img/bench-128.png \
  --prompt 'A wooden bench in a park.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model sd_x4_upscaler_img2img
```

Archived run `M001671-edit-01` generated and scored all 50 images. Its ImgEdit Judge mean was **2.08/5 (0.416)**. The 7 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
