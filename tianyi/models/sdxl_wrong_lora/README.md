# SDXL Wrong LoRA

Generate an image on one A100.

```sh
bash tianyi/models/sdxl_wrong_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/sdxl_wrong_lora/bench.png
```

The evaluation used `wrong` as the negative prompt and applied the LoRA at scale 1. The SDXL base and the corrected VAE load in FP16. All 248 tensors of the archived VAE match the published VAE after the FP16 cast. [Published adapter](https://huggingface.co/minimaxir/sdxl-wrong-lora/tree/c2db0c9d52b109f2eb09bb9175f7a92f8e1c6145) · [Corrected VAE](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix/tree/207b116dae70ace3637169f1ddd2434b91b3a8cd)

The Euler scheduler ran 50 steps at guidance 5 with 1024 × 1024 images and a CUDA generator. [Base checkpoint](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) · [Sampling parameters](config.json)

Run the 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model sdxl_wrong_lora
```

The archived detector marked 79/80 single-object and 16/20 two-object images correct. The mean category accuracy is **0.89375**. [GenEval protocol](../../../evaluation/geneval/README.md)
