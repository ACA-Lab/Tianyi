# Ikea Instructions SDXL LoRA

Generate an image on one A100.

```sh
bash tianyi/models/ikea_instructions_xl/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/ikea_instructions_xl/bench.png
```

The run applied `ikea_instructions_xl_v1_5.safetensors` to SDXL 1.0 and generated 512 × 512 images in FP16 with 50 Euler steps, guidance 7.5 and a CPU generator. [Published adapter](https://huggingface.co/ostris/ikea-instructions-lora-sdxl/tree/2d52c237188a9d16a543ffc5808a44664f39fa4e) · [Base checkpoint](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) · [Sampling parameters](config.json)

Run the 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model ikea_instructions_xl
```

The archived detector marked 54/80 single-object and 7/20 two-object images correct. The mean category accuracy is **0.5125**. [GenEval protocol](../../../evaluation/geneval/README.md)
