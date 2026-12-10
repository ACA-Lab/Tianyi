# Qwen-Image Realism on MLU590

Realism is a LoRA for Qwen-Image. The runner uses the original Quanto W8A16 quantized values and materializes them as BF16 weights for MLU matmul. The transformer output projection stays in BF16, and the runner loads the LoRA after materialization. The shared sampling settings use 50 steps, true CFG 5 and 1024 × 1024 output. [Base checkpoint](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6) · [Adapter](https://huggingface.co/flymy-ai/qwen-image-realism-lora/tree/9b5a5951d4f9c998349000aeb84bc2823fc7975f)

```sh
bash tianyi/platforms/MLU_590/qwen_image_realism/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The evaluator generates 100 images and scores them with the shared GenEval CPU runtime. Both archived runs scored 0.94375. [Evaluation protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model qwen_image_realism
```
