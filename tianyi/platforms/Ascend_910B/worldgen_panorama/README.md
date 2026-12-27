# WorldGen Panorama on Ascend 910B

The runner downloads the [WorldGen LoRA](https://huggingface.co/LeoXie/WorldGen) and appends `, WorldGen` to the prompt. The base model is [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev).

```bash
bash tianyi/platforms/Ascend_910B/worldgen_panorama/run.sh --prompt 'A cabin in a snowy forest' --output /outputs/cabin.png
```

Score the [GPT-Eval3D](https://github.com/3DTopia/GPTEval3D) cabin prompt with [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14).

```bash
bash tianyi/platforms/Ascend_910B/worldgen_panorama/run.sh --evaluate
```
