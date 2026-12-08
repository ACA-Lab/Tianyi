# SDXL Wrong LoRA

Generate an image on one A100.

```sh
bash tianyi/models/sdxl_wrong_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/sdxl_wrong_lora/bench.png
```

The evaluation used `wrong` as the negative prompt and applied the LoRA at scale 1. The SDXL base and corrected VAE load in FP16. The runner downloads the same FP16 VAE file used in the archive. [Published adapter](https://huggingface.co/minimaxir/sdxl-wrong-lora/tree/c2db0c9d52b109f2eb09bb9175f7a92f8e1c6145) · [Corrected VAE](https://huggingface.co/Linaqruf/animagine-xl-2.0/tree/6591f1e6747818b06e323f3f0ea3afea45edf2c8/vae)

The Euler scheduler ran 50 steps at guidance 5 with 1024 × 1024 images and a CUDA generator. [Base checkpoint](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) · [Sampling parameters](config.json)

Run the 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model sdxl_wrong_lora
```

The archived detector marked 79/80 single-object and 16/20 two-object images correct. The mean category accuracy is **0.89375**. [GenEval protocol](../../../evaluation/geneval/README.md)
