# FLUX Morgenstern on MLU590

[Morgenstern](https://huggingface.co/openfree/morgenstern) is a text-to-image LoRA for FLUX.1-dev. It uses the [A100 settings](../../../models/openfree_flux_morgenstern/config.json) for 512 × 512 images, 20 FlowMatch Euler steps and guidance 3.5.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The launcher downloads FLUX.1-dev from ModelScope and the LoRA from Hugging Face. It runs the model in BF16 on one MLU590 and moves inactive components to host memory.

```sh
bash tianyi/platforms/MLU_590/openfree_flux_morgenstern/run.sh \
  --prompt 'a small lighthouse at dusk' --seed 42 --output /outputs/lighthouse.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model openfree_flux_morgenstern
```

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images with seeds 42–141. The CPU scorer averages the accuracies for 80 single-object and 20 two-object prompts.
