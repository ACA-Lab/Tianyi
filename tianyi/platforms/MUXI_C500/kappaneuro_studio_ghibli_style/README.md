# KappaNeuro Studio Ghibli Style on MetaX C500

[Studio Ghibli Style](https://huggingface.co/KappaNeuro/studio-ghibli-style/tree/da9711562e9090a3d5cacc0b5c874b81a11f80f3) is a LoRA for illustrated scenes on SDXL Base 1.0. C500 uses the A100 pipeline and its default LoRA strength of 1.0. It samples in FP16 with 50 Euler steps, guidance 7.5 and a seeded CPU generator. The VAE decodes in FP32.

## Inference

From the repository root, build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned render node. The launcher downloads [SDXL Base 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0/files?Revision=3bc892782d6062ef9e880390ee8b2d5d69273f38) and the LoRA on first use. Use the author's trigger phrase for a single 512 × 512 image.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
bash tianyi/platforms/MUXI_C500/kappaneuro_studio_ghibli_style/run.sh \
  --prompt 'Studio Ghibli Style - a hillside village at dusk' \
  --seed 42 --output /outputs/kappaneuro_studio_ghibli_style/village.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 original prompts and seeds 42 through 141. It reports the mean of single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model kappaneuro_studio_ghibli_style
```
