# Voice Crown Necklace on MLU590

[Voice Crown Necklace](https://huggingface.co/openfree/voice-crown-necklace) is a text-to-image LoRA for FLUX.1-dev. The [A100 configuration](../../../models/openfree_flux_voice_crown_necklace/config.json) uses 20 steps, guidance 3.5 and a 512 × 512 output.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The first run downloads FLUX.1-dev from ModelScope and the LoRA from Hugging Face. The CPU computes rotary frequencies in FP64. The model runs in BF16 on MLU590, with inactive components kept in host memory.

```sh
bash tianyi/platforms/MLU_590/openfree_flux_voice_crown_necklace/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image for each of the first 100 prompts with seeds 42–141. The CPU scorer averages the single-object and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model openfree_flux_voice_crown_necklace
```
