# Texture Synthesis SDXL LoRA

Generate an image on one A100.

```sh
bash tianyi/models/texture_synthesis_sdxl_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/texture_synthesis_sdxl_lora/bench.png
```

The evaluation activated the `texture-synthesis-topdown-base-condensed.safetensors` adapter at scale 1. It used 20 steps, guidance 5 and the EulerDiscreteScheduler scheduler from the base checkpoint. It generated 512 × 512 images with FP16 weights and a CUDA generator. [Published adapter](https://huggingface.co/dog-god/texture-synthesis-sdxl-lora/tree/ac5f85b58ba61efba677220459dd3aa53f5abbd7) · [Base checkpoint](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) · [Sampling parameters](config.json)

Run the 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model texture_synthesis_sdxl_lora
```

The archived detector marked 45/80 single-object and 3/20 two-object images correct. The mean category accuracy is **0.35625**. [GenEval protocol](../../../evaluation/geneval/README.md)
