# Zipatrious XL v1.0b on MLU590

Zipatrious XL v1.0b is a merged SDXL checkpoint from deadman44. Both platforms download the same pinned checkpoint and use FP16 weights, 512 × 512 output, 50 Euler steps, guidance 7.5 and a CPU noise generator. On MLU590, 16 UNet convolutions use FP32 accumulation and return FP16 activations. [Model weights](https://huggingface.co/deadman44/SDXL_Photoreal_Merged_Models/tree/908b950d7f8e061c86aecf6adf8f0a59cc8ad829)

## Inference

```sh
bash tianyi/platforms/MLU_590/zipatrious_xl_v1_0b/run.sh --prompt 'a photo of a bench after the rain' --seed 42 --output /outputs/zipatrious_xl_v1_0b/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model zipatrious_xl_v1_0b
```

The archived GenEval score over 100 prompts was 0.80000 on both platforms.
