# Krea 2 Realism LoRA on MLU590

Realism is a Krea 2 Turbo adapter for portrait-format images. The BF16 model and adapter stay on one MLU590. It generates 1280 × 1600 images with eight FlowMatch Euler steps, guidance 0 and a CPU seed generator. The Turbo checkpoint downloads from ModelScope, and the adapter, text encoder and VAE download from Hugging Face. [Adapter](https://huggingface.co/gokaygokay/Krea-2-Realism-LoRA/tree/32f0436ac10e985134364e7555898c9f121a46ce) · [Sampling settings](../../../models/krea_2_realism_lora/config.json)

```sh
bash tianyi/platforms/MLU_590/krea_2_realism_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/krea_2_realism_lora/bench.png
```

GenEval generates the same 100 prompts on MLU590 and scores the images on CPU. The archived score was **0.94375** on MLU590 and **0.9375** on A100. [GenEval](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model krea_2_realism_lora
```
