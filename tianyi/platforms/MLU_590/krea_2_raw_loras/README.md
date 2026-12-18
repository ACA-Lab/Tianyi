# Krea 2 Raw with the A_J_Lee LoRA on MLU590

[This portrait LoRA](https://huggingface.co/pmczip/Krea2Raw_Loras) uses the trigger `4j133`. The [shared loader](../../../models/krea_2_raw_loras/infer.py) applies it to Krea 2 Raw at strength 0.8. Both platforms use BF16, 28 steps, guidance 4 and a CPU random generator.

## Inference

The first run downloads Krea 2 Raw and Qwen3-VL from ModelScope, then the VAE and LoRA from Hugging Face. MLU590 uses PyTorch scaled dot product attention with the original attention mask and scale.

```sh
bash tianyi/platforms/MLU_590/krea_2_raw_loras/run.sh \
    --prompt '4j133, a portrait in natural light' --seed 42 --output /outputs/portrait.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts without the trigger, seeds 42–141 and one 512 × 512 image per prompt. The CPU scorer averages the single-object and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model krea_2_raw_loras
```
