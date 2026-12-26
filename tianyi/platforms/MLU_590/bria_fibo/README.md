# FIBO on MLU590

FIBO is Bria’s text-to-image model. It generates 1024 × 1024 images using a BF16 transformer and SmolLM3 text encoder. Both platforms use 50 flow-matching steps and guidance 5. Accept Bria’s terms on Hugging Face and sign in before the first run. [Model weights](https://huggingface.co/briaai/FIBO/tree/7c7e00ca081f6cd24bbbd745d13cc214484c9199)

## Inference

```sh
bash tianyi/platforms/MLU_590/bria_fibo/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bria_fibo/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model bria_fibo
```

The evaluation generates one image for each of the original 100 GenEval prompts and scores them with the shared CPU judge. [Evaluation protocol](../../../../evaluation/geneval/README.md)
