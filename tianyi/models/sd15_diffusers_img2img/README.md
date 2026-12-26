# Stable Diffusion 1.5 image-to-image

The runner loads the FP16 image-to-image pipeline from the pinned Diffusers release, including its PNDM scheduler, CLIP safety checker and image processor. It resizes each input to 768 × 512 and uses 50 requested steps, strength 0.75, guidance 7.5 and each fixture's CUDA seed. [Model revision](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/sd15_diffusers_img2img/run.sh \
  --image /workspace/tianyi/models/sd15_diffusers_img2img/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model sd15_diffusers_img2img
```

Archived run `M001938-edit-01` generated and scored all 50 images. Its ImgEdit Judge mean was **2.53/5 (0.506)**. Fifteen replies violated the rubric's ordering constraint and retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
