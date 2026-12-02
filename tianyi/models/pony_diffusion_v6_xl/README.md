# Pony Diffusion V6 XL

Generate an image on one A100.

```sh
bash tianyi/models/pony_diffusion_v6_xl/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/pony_diffusion_v6_xl/bench.png
```

The UNet, both text encoders and VAE in the public Diffusers release match the four checkpoint files in the archived run. The run sampled 512 × 512 images with 50 Euler steps, guidance 7.5, an empty negative prompt and a CPU random generator. It used FP16 denoising and FP32 VAE decoding. [Indexed checkpoint](https://huggingface.co/LyliaEngine/Pony_Diffusion_V6_XL/tree/14885f1c01d7723bcbf676773def286c1fd733bc) · [Diffusers components](https://huggingface.co/stablediffusionapi/Pony-Diffusion-V6-XL/tree/e4aa34ab663e915113703e0e3ea365a14f0d0e46) · [Sampling parameters](config.json)

Run the full 100-prompt evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model pony_diffusion_v6_xl
```

The archived detector marked 59/80 single-object and 5/20 two-object images correct. The mean category accuracy is **0.49375**. [GenEval protocol](../../../evaluation/geneval/README.md)
