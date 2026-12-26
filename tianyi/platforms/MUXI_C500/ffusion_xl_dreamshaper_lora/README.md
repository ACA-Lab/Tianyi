# FFusion XL DreamShaper LoRA on MetaX C500

This SDXL adapter applies the DreamShaper style to images generated from text. Both platforms use the FF.73 adapter at scale 0.8 on FFXL400 v1.1 with FP16 weights. The sampling recipe uses 768 × 768 images, 20 Euler steps, guidance 5 and a seeded CPU generator. [Adapter collection](https://huggingface.co/FFusion/400GB-LoraXL/tree/160b7ed14a92c995b5145c669b21d40d1c9b0b1f) · [Base weights](https://huggingface.co/FFusion/FFXL400/tree/61df200bd2afb2a87a049b98f98584e9a02410b5)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the base and adapter from Hugging Face and the SDXL configuration from ModelScope. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/ffusion_xl_dreamshaper_lora/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

The evaluator scores object presence and counts on the 100 fixed GenEval prompts. Both C500 and A100 scored **0.80000**. [GenEval data and evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ffusion_xl_dreamshaper_lora
```
