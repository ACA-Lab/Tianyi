# FlashSDXL on MLU590

[FlashSDXL](https://huggingface.co/jasperai/flash-sdxl/tree/84e93604226d43e74ae9085a98ea4eaee57d8600) is a distilled LoRA that generates a 1024 × 1024 image in four steps. The first run downloads the adapter and [SDXL 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) from Hugging Face.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images) and run from the repository root. The [pipeline](../../../models/flash_sdxl/config.json) fuses the LoRA at scale 1 in FP32. It uses the author's LCM scheduler with trailing timesteps and guidance set to zero.

```sh
bash tianyi/platforms/MLU_590/flash_sdxl/run.sh --prompt 'a raccoon reading in a forest' --seed 42 --output /outputs/flash_sdxl.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts. Both platforms generate the initial noise on the CPU with seeds 42–141.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flash_sdxl
```
