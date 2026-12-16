# Haunted Linework FLUX on MLU590

[Haunted Linework](https://huggingface.co/alvdansen/haunted_linework_flux/tree/22811d1383dd9ce2d01e918bb741b9f97568fa94) is a line art LoRA for FLUX.1-dev. It runs at scale 1.0 with the [A100 settings](../../../models/haunted_linework_flux/config.json) of 20 steps, guidance 3.5 and 512 × 512 pixels.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The first run downloads FLUX.1-dev from ModelScope and the LoRA from Hugging Face. The MLU runs the model in BF16. Inactive components stay in host memory, and the CPU computes the rotary frequencies in FP64.

```sh
bash tianyi/platforms/MLU_590/haunted_linework_flux/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts unchanged, with seeds 42–141. The CPU scorer reproduced all 100 A100 decisions. The two-category mean was **0.71875** on MLU590 and **0.6875** on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model haunted_linework_flux
```
