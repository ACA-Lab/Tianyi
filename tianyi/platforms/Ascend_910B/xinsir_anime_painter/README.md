# Anime Painter on Ascend 910B

Color a sketch with [Anime Painter](https://huggingface.co/xinsir/anime-painter/tree/18185a73b6e7fe49f2f2de1bb9d7db0b74a41773) and [SDXL 1.0](https://modelscope.cn/models/stabilityai/stable-diffusion-xl-base-1.0). The runner downloads both checkpoints.

```bash
bash tianyi/platforms/Ascend_910B/xinsir_anime_painter/run.sh \
    --image /workspace/tianyi/models/xinsir_anime_painter/avatar-line.png --prompt 'a smiling character in a blue shirt' \
    --seed 42 --output /outputs/xinsir_anime_painter/avatar.png
```

The first 100 [GenEval prompts](../../../../evaluation/geneval/) use a uniform gray control image (RGB 127, 127, 127).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model xinsir_anime_painter
```
