# FLUX-SyntheticAnime on MLU590

[FLUX-SyntheticAnime](https://huggingface.co/dataautogpt3/FLUX-SyntheticAnime) is an anime illustration LoRA for FLUX.1-dev. The [A100 configuration](../../../models/flux_synthetic_anime/config.json) uses the adapter at strength 1, with 20 FlowMatch Euler steps and guidance 3.5.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The launcher downloads FLUX.1-dev from ModelScope and the adapter from Hugging Face. MLU590 runs the model in BF16 and moves inactive components to host memory. The CPU computes rotary frequencies in FP64.

```sh
bash tianyi/platforms/MLU_590/flux_synthetic_anime/run.sh \
    --prompt 'a hillside town at sunset' --seed 42 --output /outputs/town.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images at 768 × 768 with seeds 42–141. The CPU scorer averages the single-object and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_synthetic_anime
```
