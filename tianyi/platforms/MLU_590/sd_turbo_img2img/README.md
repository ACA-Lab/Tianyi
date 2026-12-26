# SD-Turbo Image-to-Image on MLU590

SD-Turbo edits a source image with the FP16 Stable Diffusion model from Stability AI. The launcher resizes the input to 512 × 512 and requests two Euler steps with strength 0.5 and guidance 0. The strength leaves one denoising step. The [pinned checkpoint](https://huggingface.co/stabilityai/sd-turbo/tree/b261bac6fd2cf515557d5d0707481eafa0485ec2) downloads on first use.

Example input · [castle.jpg](../../../models/sd_turbo_img2img/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/sd_turbo_img2img/run.sh \
  --image /workspace/tianyi/models/sd_turbo_img2img/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/output.png
```

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model sd_turbo_img2img
```

Evaluation uses the 50 fixed ImgEdit prompts and the BF16 Judge with its slow image processor. See the [evaluation protocol](../../../../evaluation/imgedit/README.md).
