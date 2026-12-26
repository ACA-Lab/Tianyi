# TwinFlow Qwen-Image on MLU590

TwinFlow Qwen-Image is a few-step text-to-image model based on Qwen-Image. The runner downloads the pinned v1.0 weights and uses the author's UnifiedSampler with two steps and CFG 0 at 768 × 1024. The BF16 components move to MLU590 for inference as needed. The sampler performs its original FP64 integration on the CPU. [Model weights](https://huggingface.co/inclusionAI/TwinFlow/tree/d8b275c0e74b55445f703efb755b247ab8def220)

## Inference

```sh
bash tianyi/platforms/MLU_590/twinflow_qwen_image/run.sh --prompt 'A bicycle leaning against a brick wall' --seed 42 --output /outputs/twinflow-qwen.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model twinflow_qwen_image
```

The evaluator generates one image for each of the first 100 GenEval prompts.
