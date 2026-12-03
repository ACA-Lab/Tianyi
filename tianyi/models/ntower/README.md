# Namsan Tower LoRA

Generate images with the Namsan Tower LoRA on FLUX.1-dev. The launcher downloads the LoRA from Hugging Face and the BF16 base from ModelScope. Inference uses one A100 with CPU offload. [LoRA and license](https://huggingface.co/seawolf2357/ntower/tree/286feaf49a72bb784f3c5889aa56439aff248474) · [Base weights](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files?Revision=7a2a78fe44f3a51c8ab95f1b6de4de8148def560)

```sh
bash tianyi/models/ntower/run.sh --prompt 'namsan tower over Seoul at dusk' --output /outputs/ntower/seoul.png
```

```sh
python3 evaluation/geneval/evaluate.py --model ntower
```

The archived A100 run scored **0.86875** on the first 100 GenEval prompts. It generated 512 × 512 images with 20 denoising steps, guidance 3.5, and CUDA seeds 42–141. The frozen prompts omit the trigger phrase, so the benchmark measures prompt adherence. [GenEval protocol](../../../evaluation/geneval/README.md)
