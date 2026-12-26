# EimisAnimeDiffusion 1.0v on MLU590

[EimisAnimeDiffusion](https://huggingface.co/eimiss/EimisAnimeDiffusion_1.0v/tree/e0ff075fad646119bbbdb8c2d5f6fbb41f5c34a8) is an anime-style SD 1.5 checkpoint. The image-to-image runner downloads the pinned Diffusers weights, resizes the RGB source to 768 × 512, and uses FP16 with PNDM, 50 requested steps, strength 0.75 and guidance 7.5.

## Inference

Example input · [castle.jpg](../../../models/eimis_anime_diffusion_img2img/castle.jpg)

```bash
tianyi/platforms/MLU_590/eimis_anime_diffusion_img2img/run.sh \
  --image /workspace/tianyi/models/eimis_anime_diffusion_img2img/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model eimis_anime_diffusion_img2img
```

The 50 archived ImgEdit cases scored 0.478 on MLU590 and 0.488 on A100.
