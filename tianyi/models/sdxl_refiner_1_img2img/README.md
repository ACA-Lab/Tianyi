# SDXL Refiner 1.0 image-to-image

The A100 runner passes each original RGB fixture directly to the FP16 refiner. The released CLIP text encoder with projection, UNet, VAE and Euler discrete scheduler run in Diffusers 0.39.0. Sampling uses 50 requested steps, strength 0.3, guidance 5.0, aesthetic scores 6.0 and 2.5, and the fixture's CPU seed. [Scored model revision](https://huggingface.co/stabilityai/stable-diffusion-xl-refiner-1.0/tree/5d4cfe854c9a9a87939ff3653551c2b3c99a4356)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/sdxl_refiner_1_img2img/run.sh \
  --image /workspace/tianyi/models/sdxl_refiner_1_img2img/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model sdxl_refiner_1_img2img
```

Archived run `M001927-edit-05` generated and scored all 50 images. Its ImgEdit Judge mean was **2.62/5 (0.524)**. The 16 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
