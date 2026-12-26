# Ikea Instructions SDXL LoRA

This SDXL adapter turns text prompts into illustrations in the style of
furniture assembly guides. The first run downloads SDXL 1.0 and the published
LoRA. C500 uses the same FP16 pipeline and 512 × 512 sampling settings as
A100, with 50 Euler steps, guidance 7.5 and a CPU generator. Selected LoRA
convolutions accumulate in FP32 on C500 and return FP16.
[SDXL weights](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) ·
[Published LoRA](https://huggingface.co/ostris/ikea-instructions-lora-sdxl)

Run inference from the repository root with the shared MUXI C500 image.

```sh
bash tianyi/platforms/MUXI_C500/ikea_instructions_xl/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The evaluator uses the same 100 GenEval prompts and seeds as A100. The mean
category accuracy was 0.51250 on A100 and 0.50625 on C500.
[GenEval dataset and setup](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ikea_instructions_xl
```
