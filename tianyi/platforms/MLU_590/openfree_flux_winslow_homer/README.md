# Winslow Homer on MLU590

[Winslow Homer](https://huggingface.co/openfree/winslow-homer) is a FLUX.1-dev LoRA for images in the style of the American painter Winslow Homer. The [A100 configuration](../../../models/openfree_flux_winslow_homer/config.json) uses 20 steps, guidance 3.5 and a 512 × 512 output.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The first run downloads FLUX.1-dev from ModelScope and the LoRA from Hugging Face. The CPU computes rotary frequencies in FP64. The model runs in BF16 on MLU590, with inactive components kept in host memory.

```sh
bash tianyi/platforms/MLU_590/openfree_flux_winslow_homer/run.sh \
    --prompt 'a fishing boat on a choppy sea' --seed 42 --output /outputs/boat.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image for each of the first 100 prompts with seeds 42–141. The CPU scorer averages the single-object and two-object accuracies. Winslow Homer scored **0.84375** on MLU590 and **0.86250** on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model openfree_flux_winslow_homer
```
