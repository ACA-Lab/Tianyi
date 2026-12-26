# IKEA Instructions XL on MLU590

[IKEA Instructions XL](https://huggingface.co/ostris/ikea-instructions-lora-sdxl/tree/2d52c237188a9d16a543ffc5808a44664f39fa4e) draws black-and-white illustrations in the style of a furniture assembly manual. Describe the object or the steps you want to show. No trigger word is needed.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images) first. The first run downloads [SDXL 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) and the LoRA from Hugging Face. A single MLU590 runs the [A100 configuration](../../../models/ikea_instructions_xl/config.json) in FP16 with adapter weight 1.0, 50 Euler steps, guidance 7.5 and an empty negative prompt.

```sh
bash tianyi/platforms/MLU_590/ikea_instructions_xl/run.sh \
    --prompt 'an assembly diagram for a small wooden bookshelf' --seed 42 --output /outputs/ikea_instructions_xl/sample.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md#mlu590) generates a 512 × 512 image for each of the first 100 prompts using CPU seeds 42–141. It averages the single-object and two-object accuracies and writes the scores and images to `outputs/ikea_instructions_xl/geneval100-mlu590/`.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model ikea_instructions_xl
```
