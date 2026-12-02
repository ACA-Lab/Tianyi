# FlashSDXL

Generate an image on one A100.

```sh
bash tianyi/models/flash_sdxl/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/flash_sdxl/bench.png
```

The archived run activated the FlashSDXL LoRA at scale 1 on SDXL 1.0. It used 50 LCM steps with leading timestep spacing, guidance 7.5 and a CPU generator at 512 × 512. The UNet ran in FP16 and the VAE decoded in FP32. [Published adapter](https://huggingface.co/jasperai/flash-sdxl/tree/84e93604226d43e74ae9085a98ea4eaee57d8600) · [Base checkpoint](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) · [Sampling parameters](config.json)

Run the 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model flash_sdxl
```

The archived detector marked 1/80 single-object and 0/20 two-object images correct. The mean category accuracy is **0.00625**. [GenEval protocol](../../../evaluation/geneval/README.md)
