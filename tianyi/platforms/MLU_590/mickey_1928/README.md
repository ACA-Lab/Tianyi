# Mickey 1928 on MLU590

Mickey 1928 is an SDXL LoRA for black-and-white illustrations of the 1928 cartoon character. The runner applies the adapter at scale 1.0 to SDXL 1.0 in FP16. It generates 512 × 512 images with 50 Euler steps, guidance 7.5 and CPU-seeded noise. [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b) · [LoRA](https://huggingface.co/Pclanglais/Mickey-1928/blob/e4700b8de64b68371bf3f6b2cf408ddcd32d8d01/pytorch_lora_weights.safetensors)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the base model and adapter from the linked repositories. With the default output mount, this command writes `outputs/mickey_1928/sample.png`.

```sh
bash tianyi/platforms/MLU_590/mickey_1928/run.sh \
  --prompt 'a black-and-white cartoon of Mickey at the wheel of a riverboat' --seed 42 --output /outputs/mickey_1928/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.32500**, with 40/80 and 3/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model mickey_1928
```

Images, detector results and `geneval_metrics.json` go to `outputs/mickey_1928/geneval100-mlu590/`.
