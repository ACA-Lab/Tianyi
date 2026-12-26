# SDXL 1.0 inpainting 0.1

The A100 runner loads the FP16 Diffusers release with its nine-channel inpainting UNet, both CLIP text encoders, VAE and Euler discrete scheduler. It resizes each input to 1024 × 1024 and uses a white mask over the entire image, as the 50 benchmark examples provide the source image and editing instruction without a region mask. Sampling uses 20 steps, guidance 8.0, strength 0.99 and each fixture's CUDA seed. The archived pipeline disabled watermarking. [Model release](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1/tree/115134f363124c53c7d878647567d04daf26e41e)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/sdxl_inpainting_0_1/run.sh \
  --image /workspace/tianyi/models/sdxl_inpainting_0_1/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model sdxl_inpainting_0_1
```

Archived run `M000505-edit-08` generated and scored all 50 images. Its ImgEdit Judge mean was **2.26/5 (0.452)**. Fourteen responses violated the rubric's ordering constraint and retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
