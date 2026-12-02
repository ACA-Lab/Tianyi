# Illustrious XL v0.1

Generate an image on one A100.

```sh
bash tianyi/models/illustrious_xl_v0_1/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/illustrious_xl_v0_1/bench.png
```

The run used the author's `Illustrious-XL-v0.1.safetensors` from the early-release collection. It loaded the pipeline in FP16 and decoded with an FP32 VAE. Sampling used 512 × 512 images, 50 Euler steps, guidance 7.5 and a CPU random generator. [Published checkpoint](https://huggingface.co/OnomaAIResearch/Illustrious-xl-early-release-v0/blob/dca0dac303e6dc4b0c31d8001bc685b89b5d0204/Illustrious-XL-v0.1.safetensors) · [SDXL configuration](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) · [Sampling parameters](config.json)

Run the 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model illustrious_xl_v0_1
```

The archived detector marked 23/80 single-object and 0/20 two-object images correct. The mean category accuracy is **0.14375**. [GenEval protocol](../../../evaluation/geneval/README.md)
