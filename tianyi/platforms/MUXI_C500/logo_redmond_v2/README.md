# LogoRedmond V2 on MetaX C500

LogoRedmond V2 is an SDXL LoRA for generating logo designs. The C500 launcher shares the A100 FP16 pipeline and uses the adapter at its default weight. Both platforms use 512 × 512 output, 20 Euler steps, guidance 5.0, and a seeded CUDA generator. [Published adapter](https://huggingface.co/artificialguybr/LogoRedmond-LogoLoraForSDXL-V2/tree/9ac7f809201877d5dd82e2fb6b6932f28bb41378)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the LoRA from Hugging Face and the SDXL base from ModelScope. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/logo_redmond_v2/run.sh \
  --prompt 'a logo for a coffee shop with a stylized cup' \
  --seed 42 --output /outputs/coffee-logo.png
```

## Evaluation

Mean category accuracy over the same 100 GenEval prompts was **0.53125** in the C500 retest and **0.55** in the A100 reference run. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model logo_redmond_v2
```
