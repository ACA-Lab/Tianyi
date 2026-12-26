# LCM SDXL image-to-image

The A100 runner loads the FP16 variant of Stable Diffusion XL Base 1.0 and constructs the LCM scheduler from the base scheduler configuration. It loads the released consistency UNet in place of the base UNet. Each source is converted to RGB and resized to 1024 × 1024 with Lanczos. Sampling requests four steps with strength 0.5, guidance 1.5 and the fixture's CUDA seed. The pipeline disables watermarking. [Target revision](https://huggingface.co/latent-consistency/lcm-sdxl/tree/8b5d1b76b33abc5a5887c3f9ee8bffea2365dfe1) · [Base revision](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/lcm_sdxl/run.sh \
  --image /workspace/tianyi/models/lcm_sdxl/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model lcm_sdxl
```

Archived run `M001068-edit-01` generated and scored all 50 images. Its ImgEdit Judge mean was **2.67/5 (0.534)**. The 19 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
