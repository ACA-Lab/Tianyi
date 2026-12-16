# Boreal Qwen-Image on MLU590

Boreal combines two LoRAs for Qwen-Image. The general adapter runs at scale 1.0
and the portrait adapter at 0.7. The pipeline keeps idle weights in host memory
and moves each layer to MLU590 for BF16 inference.

## Inference

Run from the repository root. The first run downloads
[Qwen-Image](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6)
and [both adapters](https://huggingface.co/kudzueye/boreal-qwen-image/tree/4a028722116f0e858791db0642e6e763d8720662).
The [shared configuration](../../../models/boreal_qwen_image/config.json)
uses 20 steps at 512 × 512, true CFG 4.0 and a CPU generator. It leaves the
negative prompt unset, so the transformer runs once per step.

```bash
bash tianyi/platforms/MLU_590/boreal_qwen_image/run.sh \
    --prompt 'a portrait in morning light' --seed 42 --output /outputs/boreal_qwen_image/portrait.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model boreal_qwen_image
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds
42–141. The CPU evaluator counted 68/80 single-object and 6/20 two-object prompts
as correct. Mean accuracy was **0.57500** on MLU590 and **0.60000** on A100.
