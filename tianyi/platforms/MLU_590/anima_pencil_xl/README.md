# Anima Pencil XL v5 on MLU590

[Anima Pencil XL v5](https://huggingface.co/bluepen5805/anima_pencil-XL/tree/d5cf6661bd6a7dbb18158b6e1d766a8dd7aa1a7e) is an SDXL checkpoint for anime illustrations. Its weights include both text encoders and the VAE.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images) first. The first run downloads the v5 checkpoint and SDXL configuration from Hugging Face. A single MLU590 uses the [A100 settings](../../../models/anima_pencil_xl/config.json) with FP16 weights, 50 Euler steps and guidance 7.5. Both platforms omit the negative prompt.

```sh
bash tianyi/platforms/MLU_590/anima_pencil_xl/run.sh \
    --prompt 'a quiet street under cherry blossoms' --seed 42 --output /outputs/anima_pencil_xl/street.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md#mlu590) generates one 512 × 512 image for each of the first 100 prompts with CPU seeds 42–141. It averages single-object and two-object accuracy and writes the results to `outputs/anima_pencil_xl/geneval100-mlu590/`.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model anima_pencil_xl
```
