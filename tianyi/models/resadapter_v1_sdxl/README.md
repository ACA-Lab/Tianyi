# ResAdapter v1 SDXL

ResAdapter adds resolution adaptation to SDXL 1.0. The launcher downloads the v1 SDXL LoRA and UNet normalization weights from Hugging Face and the base from ModelScope. [Adapter](https://huggingface.co/jiaxiangc/res-adapter/tree/b690a9798e7a33369e4c6805127df4bb9df19c70/resadapter_v1_sdxl) · [Base model](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0/files?Revision=3bc892782d6062ef9e880390ee8b2d5d69273f38)

```sh
bash tianyi/models/resadapter_v1_sdxl/run.sh --prompt 'a mountain climber in a red jacket' --output /outputs/resadapter_v1_sdxl/climber.png
```

```sh
python3 evaluation/geneval/evaluate.py --model resadapter_v1_sdxl
```

The archived run scored **0.81875** on the first 100 GenEval prompts. It generated one 512 × 512 image per prompt on one A100 using FP16, 50 Euler steps, guidance 7.5 and CPU seeds 42–141. [GenEval protocol](../../../evaluation/geneval/README.md)
