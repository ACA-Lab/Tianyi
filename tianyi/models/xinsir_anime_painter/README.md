# Xinsir Anime Painter

Generate an image from an RGB scribble map and a caption with Anime Painter and SDXL base 1.0. The launcher downloads the [ControlNet checkpoint](https://huggingface.co/xinsir/anime-painter/tree/18185a73b6e7fe49f2f2de1bb9d7db0b74a41773) from Hugging Face and the [SDXL base](https://modelscope.cn/models/stabilityai/stable-diffusion-xl-base-1.0) from ModelScope.

Example input · [avatar-line.png](avatar-line.png)

```bash
bash tianyi/models/xinsir_anime_painter/run.sh \
    --image /workspace/tianyi/models/xinsir_anime_painter/avatar-line.png --prompt "A cheerful cartoon character waves" \
    --seed 42 --output /outputs/anime-painter.png
```

```bash
python3 evaluation/geneval/evaluate.py --model xinsir_anime_painter
```

The archived [GenEval100](../../../evaluation/geneval/) run used one A100, 512 × 512 outputs, 50 Euler steps, CFG 7.5, and seeds 42–141. Each caption used a flat RGB (127, 127, 127) control map. The score of **0.16875** measures caption alignment under this fixed condition. GenEval accepted 23 of 80 single-object prompts and one of 20 two-object prompts.
