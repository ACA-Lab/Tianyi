# Knollingcase SD 2.0 Embedding

The `kc16` token adds the Knollingcase style to Stable Diffusion 2.0. The launcher downloads the v4 embedding from Hugging Face and the FP16 base from ModelScope. [Embedding](https://huggingface.co/ProGamerGov/knollingcase-embeddings-sd-v2-0/tree/12b0372a2bf03ce4388b5544cc3555b0f974781b) · [Base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2/files?Revision=10c1b4bed6a95ccc82f3710e71e072b1bdf54643)

```sh
bash tianyi/models/knollingcase_sd2_embedding/run.sh --prompt 'a model train in a transparent display case, kc16' --output /outputs/knollingcase_sd2_embedding/train.png
```

```sh
python3 evaluation/geneval/evaluate.py --model knollingcase_sd2_embedding
```

The archived one-A100 run scored **0.55** on the first 100 GenEval prompts. It generated 512 × 512 images with 50 DDIM steps, guidance 7.5 and CPU seeds 42–141. The text encoder and denoiser use FP16 and the VAE decodes in FP32. GenEval passes the original prompts unchanged. To activate the style, include `kc16` in your inference prompt. [GenEval protocol](../../../evaluation/geneval/README.md)
