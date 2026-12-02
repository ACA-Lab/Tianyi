# FLUX CineStill

Generate an image on one A100. The launcher downloads the FLUX.1-dev Diffusers components from ModelScope and the CineStill LoRA from Hugging Face. [Base checkpoint](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) · [CineStill adapter](https://huggingface.co/adirik/flux-cinestill/tree/8019f0437cd7e5072d04bd6420200153c7f16394)

```sh
bash tianyi/models/flux_cinestill/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_cinestill/bench.png
```

The archived A100 run used BF16 with model CPU offload, 512 × 512 images, 20 steps, guidance 3.5 and a maximum text length of 256. The benchmark passes each prompt unchanged and seeds the generator on CUDA. [Generation settings](config.json)

```sh
python3 evaluation/geneval/evaluate.py --model flux_cinestill
```

GenEval classified 79/80 single-object and 18/20 two-object outputs correctly. The archived mean category accuracy was **0.94375**. [GenEval protocol](../../../evaluation/geneval/README.md)
