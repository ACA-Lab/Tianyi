# FFusion XL DreamShaper LoRA

Generate an image on one A100.

```sh
bash tianyi/models/ffusion_xl_dreamshaper_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/ffusion_xl_dreamshaper_lora/bench.png
```

The evaluation used only `FF.73.dreamshaperXL10_alpha2Xl10.lora.safetensors` from the collection. It applied the adapter at scale 0.8 to the FFXL400 v1.1 single-file base checkpoint and generated 768 × 768 images in FP16 with 20 Euler steps, guidance 5 and a CPU generator. [Published adapter](https://huggingface.co/FFusion/400GB-LoraXL/tree/160b7ed14a92c995b5145c669b21d40d1c9b0b1f) · [Base checkpoint](https://huggingface.co/FFusion/FFXL400/tree/61df200bd2afb2a87a049b98f98584e9a02410b5) · [Sampling parameters](config.json)

Run the 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model ffusion_xl_dreamshaper_lora
```

The archived detector marked 80/80 single-object and 12/20 two-object images correct. The mean category accuracy is **0.8**. [GenEval protocol](../../../evaluation/geneval/README.md)
