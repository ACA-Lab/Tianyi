# Stable Diffusion XL Base 0.9

Accept the SDXL 0.9 research license on the model page and sign in to Hugging Face on the host. The launcher mounts the host Hugging Face cache. Generate an image on one A100.

```sh
bash tianyi/models/sdxl_base_0_9/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sdxl_base_0_9/bench.png
```

The archived GenEval run loaded the model in FP16 and promoted its VAE to FP32 for decoding. It used Euler discrete sampling, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/stabilityai/stable-diffusion-xl-base-0.9/tree/ccb3e0a2bfc06b2c27b38c54684074972c365258) · [Sampling parameters](config.json)

Generate and score 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model sdxl_base_0_9
```

The archived detector marked 30/80 single-object and 5/20 two-object images correct. The mean category accuracy is **0.3125**. [GenEval protocol](../../../evaluation/geneval/README.md)
