# FLUX Fashion Hut Modeling on MLU590

[This LoRA](https://huggingface.co/prithivMLmods/Fashion-Hut-Modeling-LoRA/tree/aa3c23596006efbbf298e6ba12f650eee2a46347)
adds a fashion photography style to FLUX.1-dev. The launcher downloads the adapter from Hugging Face and
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope. The pipeline runs in BF16 with model CPU offload.

## Inference

```bash
bash tianyi/platforms/MLU_590/prithiv_flux_fashion_hut/run.sh \
    --prompt 'A model wearing a tailored coat in a studio' --seed 42 --output /outputs/prithiv_flux_fashion_hut.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and
seeds 42–141. The sampling settings are 1024 × 1024, 28 FlowMatch Euler steps, guidance 3.5 and a 512-token limit.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model prithiv_flux_fashion_hut
```
