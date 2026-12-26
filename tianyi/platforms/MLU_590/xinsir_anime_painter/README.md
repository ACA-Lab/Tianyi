# Xinsir Anime Painter on MLU590

[Anime Painter](https://huggingface.co/xinsir/anime-painter) uses a scribble map to guide [SDXL base 1.0](https://modelscope.cn/models/stabilityai/stable-diffusion-xl-base-1.0). The launcher downloads the ControlNet from Hugging Face and SDXL from ModelScope.

## Inference

Example input · [avatar-line.png](../../../models/xinsir_anime_painter/avatar-line.png)

```sh
bash tianyi/platforms/MLU_590/xinsir_anime_painter/run.sh \
  --image /workspace/tianyi/models/xinsir_anime_painter/avatar-line.png \
  --prompt 'A cheerful cartoon character waves' \
  --seed 42 --output /outputs/anime-painter.png
```

The MLU runs the denoiser in FP16 and decodes in FP32. The CPU computes the last control projection once per drawing to match FP16 rounding on A100.

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model xinsir_anime_painter
```

GenEval uses a flat gray control map (RGB 127, 127, 127) for all 100 captions. Both platforms use seeds 42–141, 512 × 512 images, 50 Euler steps and guidance 7.5. This measures how well the images follow the captions with the control held fixed.
