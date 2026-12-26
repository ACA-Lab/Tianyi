# Stable Diffusion XL Base 1.0 image-to-image

The A100 runner retrieves the 18 pipeline files from the ModelScope mirror revision used by the benchmark. Diffusers loads the full-precision component files into FP16, including both CLIP text encoders, the UNet, VAE and Euler discrete scheduler. Each source is resized to 1024 × 1024 and sampled with 50 requested steps, strength 0.8, guidance 10.5 and the fixture's CUDA seed. [Scored model revision](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0/files?Revision=3bc892782d6062ef9e880390ee8b2d5d69273f38)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/sdxl_base_1_img2img/run.sh \
  --image /workspace/tianyi/models/sdxl_base_1_img2img/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model sdxl_base_1_img2img
```

Archived run `M001925-edit-01` generated and scored all 50 images. Its ImgEdit Judge mean was **2.56/5 (0.512)**. The 21 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
