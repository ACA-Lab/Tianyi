# UltraFlux-v1

Use the authors’ partitioned FLUX pipeline, transformer and VAE with tiled decoding and model CPU offload on one A100. The archived run used 1024 × 1024 images, 50 steps, guidance 4 and a CPU generator. [Weights](https://huggingface.co/Owen777/UltraFlux-v1/tree/ca451fff6c7d6a8f51bf682a81ff3640fdd5117b) · [Author code](https://github.com/W2GenAI-Lab/UltraFlux/tree/22c2cc7091589eb4dc85a94b2a68efb8e9f571d1) · [Configuration](config.json)

```sh
bash tianyi/models/ultraflux_v1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ultraflux_v1/bench.png
```

GenEval accepted 79/80 single-object images and 16/20 two-object images. Mean category accuracy was **0.89375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model ultraflux_v1
```
