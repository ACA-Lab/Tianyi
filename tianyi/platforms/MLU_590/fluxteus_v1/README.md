# Fluxteus v1 on MLU590

[Fluxteus v1](https://huggingface.co/dataautogpt3/FluxteusV1/tree/691a55627d8e0172572e1959006bd54bb0bb75a3)
is a FLUX text-to-image model. The [A100 workflow](../../../models/fluxteus_v1/workflow.json)
loads the transformer, both text encoders and the VAE from one checkpoint.
The transformer and text encoders run in BF16.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The launcher downloads `Fluxteus.safetensors` from Hugging Face. ComfyUI
uses 50 Euler steps with the simple schedule, CFG 1 and FLUX guidance 3.5.

```sh
bash tianyi/platforms/MLU_590/fluxteus_v1/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/fluxteus.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one 1024 × 1024
image for each of the first 100 prompts, with seeds 42–141. The detector
scores the single-object and two-object prompts on CPU.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model fluxteus_v1
```
