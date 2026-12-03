# FLUX 90s Anime Art LoRA

Apply the 90s Anime Art LoRA to FLUX.1-dev on one A100. The archived settings used FP16 on the GPU with FP32 VAE decoding, 1024 × 1024 pixels, 28 steps and a 256-token T5 limit. Guidance was 3.5 with a CPU generator. [Adapter](https://huggingface.co/glif/90s-anime-art/tree/f2911653dc6175bd3b9d8e516e216165ccc7d84d) · [Sampling settings](config.json)

```sh
bash tianyi/models/glif_90s_anime/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/glif_90s_anime/bench.png
```

GenEval accepted 76/80 single-object images and 14/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.825**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model glif_90s_anime
```
