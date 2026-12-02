# EveryJourney SDXL 0.9

Generate one image on an A100.

```sh
bash tianyi/models/everyjourney_sdxl_0_9/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/everyjourney_sdxl_0_9/bench.png
```

The archived run loaded `everyjourney-SDXL-Fp16.safetensors` in FP16 with the SDXL 1.0 base configuration. It used Euler discrete sampling, 30 steps, guidance 7 and a CUDA generator at 1024 × 1024. [EveryJourney checkpoint](https://huggingface.co/thehive/everyjourney-sdxl-0.9-finetuned/tree/31d50441951d0012287d1045754115de4f7dd0ce) · [Pinned SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) · [Sampling parameters](config.json)

Generate and score all 100 GenEval prompts.

```sh
python3 evaluation/geneval/evaluate.py --model everyjourney_sdxl_0_9
```

The archived detector marked 77/80 single-object images and 13/20 two-object images correct. The mean category accuracy is **0.80625**. [GenEval protocol](../../../evaluation/geneval/README.md)
