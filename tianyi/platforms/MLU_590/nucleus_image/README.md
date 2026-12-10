# Nucleus-Image on MLU590

[Nucleus-Image](https://huggingface.co/NucleusAI/Nucleus-Image/tree/5e963db4fd0a65c7e4faf53ca2d4eca567c4dcfa) uses a mixture-of-experts denoiser, a Qwen3-VL text encoder and text KV caching. This entry keeps the BF16 model resident on one 80 GiB MLU590. It shares the A100 settings of 1024 × 1024 output, 50 flow-matching Euler steps and guidance 4.0.

## Inference

```sh
bash tianyi/platforms/MLU_590/nucleus_image/run.sh --prompt 'A photo of a lighthouse' --seed 42 --output /outputs/lighthouse.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model nucleus_image
```

GenEval generates one image for each of the first 100 prompts with seeds 42–141.
