# MKLAN XXX NSFW Pony on MLU590

MKLAN is a Pony-based SDXL text-to-image checkpoint. The launcher downloads the [pinned Diffusers weights](https://huggingface.co/stablediffusionapi/mklan-xxx-nsfw-pony/tree/ab867c7f18d7423e25b93253312dd7e701857291). Both platforms use 512 × 512, 50 Euler steps, guidance 7.5 and seeded CPU noise. MLU reproduces CUDA FP16 rounding in the UNet GroupNorm and uses the SDXL pipeline's FP32 VAE decode.

```sh
tianyi/platforms/MLU_590/mklan_xxx_nsfw_pony/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model mklan_xxx_nsfw_pony
```

[GenEval](../../../../evaluation/geneval/README.md) scores the first 100 prompts on CPU. Both archives scored 0.85000, with 80/80 single-object and 14/20 two-object results.
