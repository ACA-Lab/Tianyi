# Versatile Diffusion Dual Guided on MLU590

Versatile Diffusion edits a reference image using both the image and
text branches of its UNet. The runner shares the published FP16 weights
and A100 settings for 512 × 512 output, 50 DDIM steps, guidance scale
7.5 and text-to-image strength 0.75.
[Model revision](https://huggingface.co/shi-labs/versatile-diffusion/tree/2926f8e11ea526b562cd592b099fcf9c2985d0b7)

Example input · [castle.jpg](../../../models/versatile_diffusion_dual_guided/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/versatile_diffusion_dual_guided/run.sh \
  --image /workspace/tianyi/models/versatile_diffusion_dual_guided/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/watercolor.png
```

Score the 50 fixed ImgEdit requests using the author’s three-dimension
ImgEdit Judge.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model versatile_diffusion_dual_guided
```
