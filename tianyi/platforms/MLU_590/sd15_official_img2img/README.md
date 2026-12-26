# Stable Diffusion v1.5 image editing on MLU590

The published [Diffusers SD 1.5 weights](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14)
edit an input image from a text prompt. Inference resizes the image to
768 × 512 and runs the FP16 pipeline with 50 requested PNDM steps,
strength 0.75 and guidance 7.5. The runner loads the published safety
checker with the rest of the pipeline.

Example input · [castle.jpg](../../../models/sd15_diffusers_img2img/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/sd15_official_img2img/run.sh \
  --image /workspace/tianyi/models/sd15_diffusers_img2img/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

ImgEdit scores 50 edited images against the original photographs and
instructions. The runner downloads the checkpoint and evaluation data.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model sd15_official_img2img
```
