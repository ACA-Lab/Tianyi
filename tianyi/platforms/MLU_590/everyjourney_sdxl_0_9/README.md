# EveryJourney SDXL 0.9 on MLU590

[EveryJourney](https://huggingface.co/thehive/everyjourney-sdxl-0.9-finetuned/tree/31d50441951d0012287d1045754115de4f7dd0ce) is an SDXL fine-tune for text-to-image generation. The MLU590 launcher shares the [A100 settings](../../../models/everyjourney_sdxl_0_9/config.json), including the negative prompt, 1024 × 1024 resolution, 30 Euler steps and guidance 7.

## Inference

Prepare the [shared A100 tables](../chronoedit_14b/README.md#inference) for the initial noise. The first run downloads the FP16 checkpoint and [SDXL base configuration](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/everyjourney_sdxl_0_9/run.sh \
    --prompt 'a photo of a bench' --seed 42 \
    --output /outputs/everyjourney_sdxl_0_9/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds 42–141. The MLU detector counted 76/80 single-object and 14/20 two-object matches. The mean category accuracy was **0.825** on MLU590 and **0.80625** on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model everyjourney_sdxl_0_9
```
