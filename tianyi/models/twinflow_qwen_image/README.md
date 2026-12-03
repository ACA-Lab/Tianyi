# TwinFlow Qwen-Image

Generate 768 × 1024 images with the author’s UnifiedSampler at 2 steps, guidance 0 and one CPU noise seed per prompt. The Qwen-Image pipeline uses BF16 with model CPU offload. It supplies an all-valid mask when the text encoder omits one and sends the prompt embeddings and mask to the sampling GPU. [Model](https://huggingface.co/inclusionAI/TwinFlow/tree/d8b275c0e74b55445f703efb755b247ab8def220) · [Native sampler](https://github.com/inclusionAI/TwinFlow/tree/a109a71b19634d9c5d5c45c3587d36b19f014917)

```sh
bash tianyi/models/twinflow_qwen_image/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/twinflow_qwen_image/bench.png
```

GenEval accepted 79/80 single-object images and 20/20 two-object images across 100 prompts. Mean category accuracy was **0.99375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model twinflow_qwen_image
```
