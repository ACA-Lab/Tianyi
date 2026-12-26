# Stable Diffusion 3 Medium image-to-image

The A100 runner loads the FP16 Stable Diffusion 3 image-to-image pipeline from the default component files, including both CLIP text encoders, T5, the diffusion transformer, VAE and flow-matching Euler scheduler. It resizes each source to 1024 × 1024 and uses 50 requested steps, strength 0.95, guidance 7.5 and the fixture's CUDA seed. This Hugging Face repository requires accepting its access terms. Authenticate in the Hugging Face cache used by the launcher before the first download. [Model revision](https://huggingface.co/stabilityai/stable-diffusion-3-medium-diffusers/tree/ea42f8cef0f178587cf766dc8129abd379c90671)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/sd3_medium_img2img/run.sh \
  --image /workspace/tianyi/models/sd3_medium_img2img/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model sd3_medium_img2img
```

Archived run `M001915-edit-01` generated and scored all 50 images. Its ImgEdit Judge mean was **2.37/5 (0.474)**. The 14 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
