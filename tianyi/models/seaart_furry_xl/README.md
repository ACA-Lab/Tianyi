# SeaArt Furry XL

Generate an image on one A100.

```sh
bash tianyi/models/seaart_furry_xl/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/seaart_furry_xl/bench.png
```

The run used `furry-xl-4.0.safetensors`, both SeaArt tokenizers and SDXL 1.0 configuration files. The checkpoint supplies the UNet, both text encoders and the VAE. The pipeline loaded in FP16 and decoded in FP32. Sampling used 50 Euler steps, guidance 7.5 and a CPU random generator at 512 × 512. [SeaArt checkpoint](https://huggingface.co/SeaArtLab/SeaArt-Furry-XL-1.0/tree/e5fbede99f4a7cbd738d337ff9e6c8fa31278741) · [SDXL configuration](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) · [Sampling parameters](config.json)

Run the 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model seaart_furry_xl
```

The archived detector marked 53/80 single-object and 9/20 two-object images correct. The mean category accuracy is **0.55625**. [GenEval protocol](../../../evaluation/geneval/README.md)
