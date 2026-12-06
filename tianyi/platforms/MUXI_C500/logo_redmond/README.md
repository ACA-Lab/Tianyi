# LogoRedmond on MetaX C500

LogoRedmond is an SDXL LoRA trained to generate logo designs. C500 and A100 use the same base, adapter, and FP16 pipeline. The shared configuration generates 512 × 512 images with 50 Euler steps, guidance 7.5, and a seeded CPU generator. [Published adapter](https://huggingface.co/artificialguybr/LogoRedmond-LogoLoraForSDXL/tree/7d0361f0d4cd5d23bbfca3e835e195cd343e25ee)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the adapter from Hugging Face and the base checkpoint from ModelScope. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/logo_redmond/run.sh \
  --prompt 'a logo for a bakery with a wheat stalk' --seed 42 --output /outputs/bakery-logo.png
```

## Evaluation

Mean category accuracy over the same 100 GenEval prompts was **0.33125** on C500 and **0.3375** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model logo_redmond
```
