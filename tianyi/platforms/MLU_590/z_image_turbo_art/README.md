# Z-Image-Turbo-Art on MLU590

[Z-Image-Turbo-Art](https://huggingface.co/wikeeyang/Z-Image-Turbo-Art/tree/69e97734d943fc94f0f35c7eb4a4839ab18d8c43) generates illustrations from text. It pairs a fine-tuned transformer with the text encoder, tokenizer and VAE from [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6). The first run downloads both from Hugging Face.

## Inference

Run from the repository root with the shared MLU590 image and [cached A100 tables](../chronoedit_14b/README.md#inference). The [A100 settings](../../../models/z_image_turbo_art/config.json) use nine steps and guidance 1 for a 1024 × 1024 image. The MLU runs the BF16 model. The CPU prepares the initial noise and applies the complex rotary embeddings.

```sh
bash tianyi/platforms/MLU_590/z_image_turbo_art/run.sh \
    --prompt 'a watercolor painting of a bench' --seed 42 --output /outputs/z_image_turbo_art/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images with seeds 42–141 and scores them on the CPU. Both platforms scored **0.900**, with 80/80 single-object and 16/20 two-object prompts correct.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model z_image_turbo_art
```
