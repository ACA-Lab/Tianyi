# FLUX 80s Cyberpunk LoRA

Apply the 80s Cyberpunk LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/fofr/flux-80s-cyberpunk/tree/6dbd03d40f8bb045a77cbc4238e269b7c89490c2) · [Sampling settings](config.json)

```sh
bash tianyi/models/fofr_flux_80s_cyberpunk/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/fofr_flux_80s_cyberpunk/bench.png
```

GenEval accepted 79/80 single-object images and 12/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.79375**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model fofr_flux_80s_cyberpunk
```
