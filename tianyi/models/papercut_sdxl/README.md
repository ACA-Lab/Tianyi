# Papercut SDXL

Generate an image on one A100.

```sh
bash tianyi/models/papercut_sdxl/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/papercut_sdxl/bench.png
```

The run applied `papercut.safetensors` to SDXL 1.0 and generated 512 × 512 images in FP16 with 50 Euler steps, guidance 7.5 and a CPU generator. [Published adapter](https://huggingface.co/TheLastBen/Papercut_SDXL/tree/b001f28d3913bc1e4a19f2564fa41e39049bec1c) · [Base checkpoint](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) · [Sampling parameters](config.json)

Run the 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model papercut_sdxl
```

The archived detector marked 68/80 single-object and 9/20 two-object images correct. The mean category accuracy is **0.65**. [GenEval protocol](../../../evaluation/geneval/README.md)
